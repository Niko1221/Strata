// engine/src/glimmer/tests/glimmer_unit_tests.cu
// CUDA unit and regression tests for strata-glimmer.
//
// Coverage:
//   1. SWA future-row causal isolation and multi-KV ring wraparound
//      (direct Split-KV kernels for FP16/Q8_0/Q5_0/Q4_0 + DFlash-2 GQA-4,
//      plus full 4-layer synthetic GlimmerEngine across all 4 KV modes and sw_win <= 0).
//   2. Prefix-reuse SWA target ring eviction and DFlash-2 draft KV eviction.
//   3. End-to-end GlimmerEngine loader with synthetic target+draft GGUF using
//      unaligned selector_rank=65, negative loader rejection cases, and wide-q geometry.
//   4. TopK-16 (1-stage and 2-stage) and k_dflash_selector_chain15 edge cases.
//   5. Leviathan and ZE verify parity with and without live drafts (Top-64 vs fallback).
//   6. Kernel-vs-CPU FP64/FP32 reference parity (RMSNorm, Q8_1, Q4_K multi/split-K,
//      Q8_0 exact 4,352-byte bounds, GLIMMER_NO_TC16=1, ActBufFormat transitions).

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "../glimmer_model.hpp"
#include "../glimmer_host_dequant.hpp"
#include "../glimmer_cpu_selector.hpp"
#include "../glimmer_suffix.hpp"
#include "../glimmer_bpe_codec.hpp"
#include "../glimmer_cpu_ffn.hpp"
#include "../glimmer_kv_pool.hpp"
#include "../glimmer_protocol.hpp"
#include "../glimmer_vision_cuda.hpp"
#define private public
#include "../glimmer_engine.hpp"
#undef private
#include "../glimmer_engine.cu"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

using namespace strata::glimmer;
namespace kern = strata::glimmer::kernels;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::ostringstream oss_;                                                           \
            oss_ << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " << (msg);                  \
            throw TestFailure(oss_.str());                                                     \
        }                                                                                      \
    } while (0)

#define CHECK_EQ(a, b, msg)                                                                    \
    do {                                                                                       \
        const auto va_ = (a);                                                                  \
        const auto vb_ = (b);                                                                  \
        if (!(va_ == vb_)) {                                                                   \
            std::ostringstream oss_;                                                           \
            oss_ << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " << (msg)                   \
                 << " (got " << va_ << ", expected " << vb_ << ")";                            \
            throw TestFailure(oss_.str());                                                     \
        }                                                                                      \
    } while (0)

static long long current_pid() {
#ifdef _WIN32
    return static_cast<long long>(_getpid());
#else
    return static_cast<long long>(::getpid());
#endif
}

static void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    const errno_t rc = _putenv_s(name, value ? value : "");
    CHECK_EQ(rc, 0, std::string("_putenv_s failed for ") + name);
#else
    const int rc = ::setenv(name, value ? value : "", 1);
    CHECK_EQ(rc, 0, std::string("setenv failed for ") + name);
#endif
}

static void unset_env_var(const char* name) {
#ifdef _WIN32
    const errno_t rc = _putenv_s(name, "");
    CHECK_EQ(rc, 0, std::string("_putenv_s unset failed for ") + name);
#else
    const int rc = ::unsetenv(name);
    CHECK_EQ(rc, 0, std::string("unsetenv failed for ") + name);
#endif
}

static bool unset_env_var_nothrow(const char* name) {
#ifdef _WIN32
    return _putenv_s(name, "") == 0;
#else
    return ::unsetenv(name) == 0;
#endif
}

static void check_all_finite(const std::vector<float>& v, const char* label) {
    for (size_t i = 0; i < v.size(); ++i) {
        CHECK_TRUE(std::isfinite(v[i]),
                   std::string(label) + " produced non-finite value at index " + std::to_string(i));
    }
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuf() = default;
    explicit DeviceBuf(size_t n) : count(n) {
        if (n > 0) GLIMMER_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    ~DeviceBuf() { reset(); }

    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
    void zero() {
        if (ptr && count) GLIMMER_CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
    }
    void poison_nan() {
        static_assert(std::is_same_v<T, float>, "poison_nan requires DeviceBuf<float>");
        if (ptr && count) {
            std::vector<float> nans(count, std::numeric_limits<float>::quiet_NaN());
            GLIMMER_CUDA_CHECK(cudaMemcpy(ptr, nans.data(), count * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    void upload(const T* src, size_t n) {
        CHECK_TRUE(n <= count, "DeviceBuf::upload out of range");
        if (n > 0) GLIMMER_CUDA_CHECK(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void upload(const std::vector<T>& v) { upload(v.data(), v.size()); }
    std::vector<T> download() const {
        std::vector<T> out(count);
        if (count > 0) GLIMMER_CUDA_CHECK(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static uint16_t f32_to_fp16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static uint16_t f32_to_bf16_bits(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &b, 2);
    return u;
}

static float bf16_bits_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static void encode_q8_0_row(const float* src, uint8_t* dst, int cols) {
    CHECK_TRUE((cols % 32) == 0, "Q8_0 cols must be divisible by 32");
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* blk = dst + static_cast<size_t>(b) * 34;
        const uint16_t dh = f32_to_fp16_bits(d);
        std::memcpy(blk, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::lrint(x[j] * id));
            q = std::max(-127, std::min(127, q));
            blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
}

static void encode_q4_k_chunk(const float* src, uint8_t* dst) {
    // 256 elements -> 144 bytes: f16 d, f16 dmin, 12B packed 6-bit scales/mins, 128B nibbles.
    float sub_max[8]{};
    float sub_min[8]{};
    for (int g = 0; g < 8; ++g) {
        float mn = 0.0f, mx = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = src[g * 32 + j];
            if (v > mx) mx = v;
            if (v < mn) mn = v;
        }
        sub_max[g] = mx;
        sub_min[g] = -mn;
    }
    float max_scale = 0.0f, max_min = 0.0f;
    for (int g = 0; g < 8; ++g) {
        const float s = (sub_max[g] + sub_min[g]) / 15.0f;
        max_scale = std::max(max_scale, s);
        max_min = std::max(max_min, sub_min[g]);
    }
    const float d = max_scale / 63.0f;
    const float dmin = max_min / 63.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const float inv_dm = (dmin > 0.0f) ? (1.0f / dmin) : 0.0f;

    uint8_t sc[8]{}, mn[8]{};
    for (int g = 0; g < 8; ++g) {
        const float s = (sub_max[g] + sub_min[g]) / 15.0f;
        sc[g] = static_cast<uint8_t>(std::max(0, std::min(63, static_cast<int>(std::lrint(s * inv_d)))));
        mn[g] = static_cast<uint8_t>(std::max(0, std::min(63, static_cast<int>(std::lrint(sub_min[g] * inv_dm)))));
    }

    const uint16_t dh = f32_to_fp16_bits(d);
    const uint16_t dmh = f32_to_fp16_bits(dmin);
    std::memcpy(dst + 0, &dh, 2);
    std::memcpy(dst + 2, &dmh, 2);
    const float d_q = fp16_bits_to_f32(dh);
    const float dm_q = fp16_bits_to_f32(dmh);

    std::memset(dst + 4, 0, 12);
    for (int j = 0; j < 4; ++j) {
        dst[4 + j] = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        dst[8 + j] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
        dst[12 + j] = static_cast<uint8_t>((sc[j + 4] & 15u) | ((mn[j + 4] & 15u) << 4));
    }

    uint8_t* qs = dst + 16;
    std::memset(qs, 0, 128);
    for (int pair = 0; pair < 4; ++pair) {
        const int g0 = pair * 2;
        const int g1 = g0 + 1;
        const float eff_d0 = d_q * sc[g0];
        const float eff_m0 = dm_q * mn[g0];
        const float eff_d1 = d_q * sc[g1];
        const float eff_m1 = dm_q * mn[g1];
        for (int j = 0; j < 32; ++j) {
            int q0 = (eff_d0 > 0.0f) ? static_cast<int>(std::lrint((src[g0 * 32 + j] + eff_m0) / eff_d0)) : 0;
            int q1 = (eff_d1 > 0.0f) ? static_cast<int>(std::lrint((src[g1 * 32 + j] + eff_m1) / eff_d1)) : 0;
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            qs[pair * 32 + j] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

static void encode_q4_k_matrix(const float* src, uint8_t* dst, int rows, int cols) {
    CHECK_TRUE((cols % 256) == 0, "Q4_K cols must be divisible by 256");
    const int chunks = cols / 256;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < chunks; ++c) {
            encode_q4_k_chunk(src + (static_cast<size_t>(r) * cols + c * 256),
                              dst + (static_cast<size_t>(r) * chunks + c) * 144);
        }
    }
}

static std::vector<uint8_t> make_matrix_bytes(uint32_t type, int n_in, int n_out, SplitMix64& rng,
                                              float scale = 0.05f) {
    const size_t total = static_cast<size_t>(n_in) * static_cast<size_t>(n_out);
    std::vector<float> vals(total);
    for (size_t i = 0; i < total; ++i) vals[i] = rng.uniform(-scale, scale);
    if (type == 0) {
        std::vector<uint8_t> out(total * 4);
        std::memcpy(out.data(), vals.data(), out.size());
        return out;
    }
    if (type == 1) {
        std::vector<uint8_t> out(total * 2);
        auto* h = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < total; ++i) h[i] = f32_to_fp16_bits(vals[i]);
        return out;
    }
    if (type == 30) {
        std::vector<uint8_t> out(total * 2);
        auto* b = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < total; ++i) b[i] = f32_to_bf16_bits(vals[i]);
        return out;
    }
    if (type == 8) {
        CHECK_TRUE((n_in % 32) == 0, "Q8_0 matrix requires n_in % 32 == 0");
        const size_t row_b = static_cast<size_t>(n_in / 32) * 34;
        std::vector<uint8_t> out(static_cast<size_t>(n_out) * row_b);
        for (int r = 0; r < n_out; ++r) {
            encode_q8_0_row(vals.data() + static_cast<size_t>(r) * n_in, out.data() + r * row_b, n_in);
        }
        return out;
    }
    if (type == 12) {
        CHECK_TRUE((n_in % 256) == 0, "Q4_K matrix requires n_in % 256 == 0");
        std::vector<uint8_t> out(static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 256) * 144);
        encode_q4_k_matrix(vals.data(), out.data(), n_out, n_in);
        return out;
    }
    throw TestFailure("Unsupported synthetic tensor type: " + std::to_string(type));
}

static std::vector<uint8_t> make_vec_bytes_f32(int len, float val) {
    std::vector<float> v(static_cast<size_t>(len), val);
    std::vector<uint8_t> out(v.size() * 4);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

class GgufWriter {
public:
    void add_str(const std::string& key, const std::string& val) {
        append_str(kv_buf_, key);
        append_u32(kv_buf_, 8);
        append_str(kv_buf_, val);
        ++n_kv_;
    }
    void add_u32(const std::string& key, uint32_t val) {
        append_str(kv_buf_, key);
        append_u32(kv_buf_, 4);
        append_u32(kv_buf_, val);
        ++n_kv_;
    }
    void add_i32(const std::string& key, int32_t val) {
        append_str(kv_buf_, key);
        append_u32(kv_buf_, 5);
        append_bytes(kv_buf_, &val, 4);
        ++n_kv_;
    }
    void add_f32(const std::string& key, float val) {
        append_str(kv_buf_, key);
        append_u32(kv_buf_, 6);
        append_bytes(kv_buf_, &val, 4);
        ++n_kv_;
    }
    void add_u32_array(const std::string& key, const std::vector<uint32_t>& vals) {
        append_str(kv_buf_, key);
        append_u32(kv_buf_, 9);
        append_u32(kv_buf_, 4);
        append_u64(kv_buf_, vals.size());
        for (uint32_t v : vals) append_u32(kv_buf_, v);
        ++n_kv_;
    }
    void add_tensor(const std::string& name, const std::vector<uint64_t>& shape,
                    uint32_t type, const std::vector<uint8_t>& data) {
        pad_to_32(data_buf_);
        const uint64_t off = data_buf_.size();
        append_bytes(data_buf_, data.data(), data.size());

        append_str(ti_buf_, name);
        append_u32(ti_buf_, static_cast<uint32_t>(shape.size()));
        for (uint64_t d : shape) append_u64(ti_buf_, d);
        append_u32(ti_buf_, type);
        append_u64(ti_buf_, off);
        ++n_tensors_;
    }
    void write_to(const std::filesystem::path& path) const {
        std::vector<uint8_t> hdr;
        append_bytes(hdr, "GGUF", 4);
        append_u32(hdr, 3);
        append_u64(hdr, n_tensors_);
        append_u64(hdr, n_kv_);
        append_bytes(hdr, kv_buf_.data(), kv_buf_.size());
        append_bytes(hdr, ti_buf_.data(), ti_buf_.size());
        pad_to_32(hdr);

        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        CHECK_TRUE(static_cast<bool>(f), "Failed to open GGUF output: " + path.string());
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        f.write(reinterpret_cast<const char*>(data_buf_.data()), static_cast<std::streamsize>(data_buf_.size()));
        CHECK_TRUE(static_cast<bool>(f), "Failed to write GGUF output: " + path.string());
    }

private:
    static void append_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    static void append_u32(std::vector<uint8_t>& buf, uint32_t v) { append_bytes(buf, &v, 4); }
    static void append_u64(std::vector<uint8_t>& buf, uint64_t v) { append_bytes(buf, &v, 8); }
    static void append_str(std::vector<uint8_t>& buf, const std::string& s) {
        append_u64(buf, s.size());
        append_bytes(buf, s.data(), s.size());
    }
    static void pad_to_32(std::vector<uint8_t>& buf) {
        while ((buf.size() & 31u) != 0) buf.push_back(0);
    }

    uint64_t n_tensors_ = 0;
    uint64_t n_kv_ = 0;
    std::vector<uint8_t> kv_buf_;
    std::vector<uint8_t> ti_buf_;
    std::vector<uint8_t> data_buf_;
};

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               ("strata_glimmer_ut_" + tag + "_" + std::to_string(current_pid()));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

struct SynthTargetSpec {
    int n_layers = 4;
    int n_embd = 256;
    int n_ff = 512;
    int n_head = 2;
    int n_kv = 2;
    int head_dim = 128;
    int vocab = 256;
    int sw_win = 16;
    uint32_t mat_type = 1; // 1=F16, 8=Q8_0, 12=Q4_K
    uint32_t embd_type = 0;
    int embd_w_override = 0;
    bool rank3_embd = false;
    bool rank4_unit_embd = false;
    bool include_pattern = true;
    uint64_t seed = 0x12345678ULL;
};

static void write_synthetic_target_gguf(const std::filesystem::path& path, const SynthTargetSpec& s) {
    SplitMix64 rng(s.seed);
    GgufWriter gw;
    gw.add_str("general.architecture", "muse-glimmer");
    gw.add_u32("muse-glimmer.block_count", static_cast<uint32_t>(s.n_layers));
    gw.add_u32("muse-glimmer.embedding_length", static_cast<uint32_t>(s.n_embd));
    gw.add_u32("muse-glimmer.feed_forward_length", static_cast<uint32_t>(s.n_ff));
    gw.add_u32("muse-glimmer.attention.head_count", static_cast<uint32_t>(s.n_head));
    gw.add_u32("muse-glimmer.attention.head_count_kv", static_cast<uint32_t>(s.n_kv));
    gw.add_u32("muse-glimmer.attention.key_length", static_cast<uint32_t>(s.head_dim));
    if (s.sw_win >= 0) {
        gw.add_u32("muse-glimmer.attention.sliding_window", static_cast<uint32_t>(s.sw_win));
    } else {
        gw.add_i32("muse-glimmer.attention.sliding_window", static_cast<int32_t>(s.sw_win));
    }
    gw.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    gw.add_f32("muse-glimmer.rope.freq_base", 500000.0f);
    gw.add_f32("muse-glimmer.final_logit_softcapping", 20.0f);
    gw.add_f32("muse-glimmer.logit_scale", 1.0f);
    gw.add_u32("tokenizer.ggml.bos_token_id", 0u);
    gw.add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(s.vocab - 1));
    gw.add_u32("tokenizer.ggml.eot_token_id", static_cast<uint32_t>(s.vocab - 2));
    if (s.include_pattern) {
        std::vector<uint32_t> pat(static_cast<size_t>(s.n_layers), 1u);
        if (s.n_layers >= 4) pat[s.n_layers - 1] = 0u; // mix sliding and full layers
        gw.add_u32_array("muse-glimmer.attention.sliding_window_pattern", pat);
    }

    const int ew = (s.embd_w_override > 0) ? s.embd_w_override : s.n_embd;
    if (s.rank3_embd) {
        const auto data = make_matrix_bytes(0, ew, s.vocab, rng, 0.25f);
        gw.add_tensor("token_embd.weight",
                      {static_cast<uint64_t>(ew), 16u, static_cast<uint64_t>(s.vocab / 16)}, 0, data);
    } else if (s.rank4_unit_embd) {
        const auto data = make_matrix_bytes(s.embd_type, ew, s.vocab, rng, 0.25f);
        gw.add_tensor("token_embd.weight",
                      {static_cast<uint64_t>(ew), static_cast<uint64_t>(s.vocab), 1u, 1u},
                      s.embd_type, data);
    } else {
        const auto data = make_matrix_bytes(s.embd_type, ew, s.vocab, rng, 0.25f);
        gw.add_tensor("token_embd.weight",
                      {static_cast<uint64_t>(ew), static_cast<uint64_t>(s.vocab)}, s.embd_type, data);
    }

    const auto one_h = make_vec_bytes_f32(s.n_embd, 1.0f);
    const auto one_d = make_vec_bytes_f32(s.head_dim, 1.0f);
    const int q_dim = s.n_head * s.head_dim;
    const int kv_dim = s.n_kv * s.head_dim;

    for (int l = 0; l < s.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        gw.add_tensor(p + "attn_norm.weight", {static_cast<uint64_t>(s.n_embd)}, 0, one_h);
        gw.add_tensor(p + "post_attention_norm.weight", {static_cast<uint64_t>(s.n_embd)}, 0, one_h);
        gw.add_tensor(p + "ffn_norm.weight", {static_cast<uint64_t>(s.n_embd)}, 0, one_h);
        gw.add_tensor(p + "post_ffw_norm.weight", {static_cast<uint64_t>(s.n_embd)}, 0, one_h);
        gw.add_tensor(p + "attn_q_norm.weight", {static_cast<uint64_t>(s.head_dim)}, 0, one_d);
        gw.add_tensor(p + "attn_k_norm.weight", {static_cast<uint64_t>(s.head_dim)}, 0, one_d);

        gw.add_tensor(p + "attn_q.weight", {static_cast<uint64_t>(s.n_embd), static_cast<uint64_t>(q_dim)},
                      s.mat_type, make_matrix_bytes(s.mat_type, s.n_embd, q_dim, rng, 0.08f));
        gw.add_tensor(p + "attn_k.weight", {static_cast<uint64_t>(s.n_embd), static_cast<uint64_t>(kv_dim)},
                      s.mat_type, make_matrix_bytes(s.mat_type, s.n_embd, kv_dim, rng, 0.08f));
        gw.add_tensor(p + "attn_v.weight", {static_cast<uint64_t>(s.n_embd), static_cast<uint64_t>(kv_dim)},
                      s.mat_type, make_matrix_bytes(s.mat_type, s.n_embd, kv_dim, rng, 0.08f));
        gw.add_tensor(p + "attn_gate.weight", {static_cast<uint64_t>(s.n_embd), static_cast<uint64_t>(q_dim)},
                      s.mat_type, make_matrix_bytes(s.mat_type, s.n_embd, q_dim, rng, 0.08f));
        gw.add_tensor(p + "attn_output.weight", {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(s.n_embd)},
                      s.mat_type, make_matrix_bytes(s.mat_type, q_dim, s.n_embd, rng, 0.06f));
        gw.add_tensor(p + "ffn_gate.weight", {static_cast<uint64_t>(s.n_embd), static_cast<uint64_t>(s.n_ff)},
                      s.mat_type, make_matrix_bytes(s.mat_type, s.n_embd, s.n_ff, rng, 0.08f));
        gw.add_tensor(p + "ffn_up.weight", {static_cast<uint64_t>(s.n_embd), static_cast<uint64_t>(s.n_ff)},
                      s.mat_type, make_matrix_bytes(s.mat_type, s.n_embd, s.n_ff, rng, 0.08f));
        gw.add_tensor(p + "ffn_down.weight", {static_cast<uint64_t>(s.n_ff), static_cast<uint64_t>(s.n_embd)},
                      s.mat_type, make_matrix_bytes(s.mat_type, s.n_ff, s.n_embd, rng, 0.06f));
    }
    gw.add_tensor("output_norm.weight", {static_cast<uint64_t>(s.n_embd)}, 0, one_h);
    gw.add_tensor("output.weight", {static_cast<uint64_t>(s.n_embd), static_cast<uint64_t>(s.vocab)},
                  1, make_matrix_bytes(1, s.n_embd, s.vocab, rng, 0.15f));
    gw.write_to(path);
}

struct SynthDraftSpec {
    int n_embd = 6656;
    int n_ff = 64;
    int n_head = 2;
    int n_kv = 2;
    int head_dim = 128;
    int vocab = 64;
    int sw_win = 16;
    int selector_rank = 65; // unaligned mod 32
    uint32_t sel_pred_type = 30;
    uint32_t sel_succ_type = 30;
    uint64_t seed = 0xCAFEBABEULL;
};

static void write_synthetic_draft_gguf(const std::filesystem::path& path, const SynthDraftSpec& d) {
    SplitMix64 rng(d.seed);
    GgufWriter gw;
    gw.add_str("general.architecture", "dflash");
    gw.add_u32("dflash.block_count", 1u);
    gw.add_u32("dflash.embedding_length", static_cast<uint32_t>(d.n_embd));
    gw.add_u32("dflash.feed_forward_length", static_cast<uint32_t>(d.n_ff));
    gw.add_u32("dflash.attention.head_count", static_cast<uint32_t>(d.n_head));
    gw.add_u32("dflash.attention.head_count_kv", static_cast<uint32_t>(d.n_kv));
    gw.add_u32("dflash.attention.key_length", static_cast<uint32_t>(d.head_dim));
    gw.add_u32("dflash.attention.sliding_window", static_cast<uint32_t>(d.sw_win));
    gw.add_u32("dflash.block_size", 16u);
    gw.add_u32("dflash.conv_kernel_size", 2u);
    gw.add_u32("dflash.conv_group_size", 16u);
    gw.add_u32("dflash.selector_rank", static_cast<uint32_t>(d.selector_rank));
    gw.add_u32("dflash.selector_top_k", 16u);
    gw.add_u32("tokenizer.ggml.mask_token_id", 1u);
    gw.add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gw.add_f32("dflash.rope.freq_base", 500000.0f);
    gw.add_f32("dflash.logit_scale", 1.0f);
    gw.add_f32("dflash.final_logit_softcapping", 0.0f);
    gw.add_u32_array("dflash.target_layers", {1u, 2u, 3u, 4u, 5u});

    const auto one_h = make_vec_bytes_f32(d.n_embd, 1.0f);
    const auto one_d = make_vec_bytes_f32(d.head_dim, 1.0f);
    const auto conv_base = make_vec_bytes_f32(4 * d.n_embd, 0.05f);

    gw.add_tensor("fc.weight", {static_cast<uint64_t>(5 * d.n_embd), static_cast<uint64_t>(d.n_embd)},
                  12, make_matrix_bytes(12, 5 * d.n_embd, d.n_embd, rng, 0.01f));
    gw.add_tensor("enc.output_norm.weight", {static_cast<uint64_t>(d.n_embd)}, 0, one_h);
    gw.add_tensor("output_norm.weight", {static_cast<uint64_t>(d.n_embd)}, 0, one_h);
    gw.add_tensor("selector_hidden.weight",
                  {static_cast<uint64_t>(d.n_embd), static_cast<uint64_t>(d.selector_rank)},
                  0, make_matrix_bytes(0, d.n_embd, d.selector_rank, rng, 0.02f));
    gw.add_tensor("selector_predecessor.weight",
                  {static_cast<uint64_t>(d.selector_rank), static_cast<uint64_t>(d.vocab)},
                  d.sel_pred_type, make_matrix_bytes(d.sel_pred_type, d.selector_rank, d.vocab, rng, 0.05f));
    gw.add_tensor("selector_successor.weight",
                  {static_cast<uint64_t>(d.selector_rank), static_cast<uint64_t>(d.vocab)},
                  d.sel_succ_type, make_matrix_bytes(d.sel_succ_type, d.selector_rank, d.vocab, rng, 0.05f));

    const int dq_dim = d.n_head * d.head_dim;
    const int dkv_dim = d.n_kv * d.head_dim;
    gw.add_tensor("blk.0.attn_norm.weight", {static_cast<uint64_t>(d.n_embd)}, 0, one_h);
    gw.add_tensor("blk.0.ffn_norm.weight", {static_cast<uint64_t>(d.n_embd)}, 0, one_h);
    gw.add_tensor("blk.0.attn_q_norm.weight", {static_cast<uint64_t>(d.head_dim)}, 0, one_d);
    gw.add_tensor("blk.0.attn_k_norm.weight", {static_cast<uint64_t>(d.head_dim)}, 0, one_d);
    gw.add_tensor("blk.0.attn_q.weight", {static_cast<uint64_t>(d.n_embd), static_cast<uint64_t>(dq_dim)},
                  12, make_matrix_bytes(12, d.n_embd, dq_dim, rng, 0.02f));
    gw.add_tensor("blk.0.attn_k.weight", {static_cast<uint64_t>(d.n_embd), static_cast<uint64_t>(dkv_dim)},
                  12, make_matrix_bytes(12, d.n_embd, dkv_dim, rng, 0.02f));
    gw.add_tensor("blk.0.attn_v.weight", {static_cast<uint64_t>(d.n_embd), static_cast<uint64_t>(dkv_dim)},
                  12, make_matrix_bytes(12, d.n_embd, dkv_dim, rng, 0.02f));
    gw.add_tensor("blk.0.attn_output.weight", {static_cast<uint64_t>(dq_dim), static_cast<uint64_t>(d.n_embd)},
                  12, make_matrix_bytes(12, dq_dim, d.n_embd, rng, 0.02f));
    gw.add_tensor("blk.0.ffn_gate.weight", {static_cast<uint64_t>(d.n_embd), static_cast<uint64_t>(d.n_ff)},
                  12, make_matrix_bytes(12, d.n_embd, d.n_ff, rng, 0.02f));
    gw.add_tensor("blk.0.ffn_up.weight", {static_cast<uint64_t>(d.n_embd), static_cast<uint64_t>(d.n_ff)},
                  12, make_matrix_bytes(12, d.n_embd, d.n_ff, rng, 0.02f));
    gw.add_tensor("blk.0.ffn_down.weight", {static_cast<uint64_t>(d.n_ff), static_cast<uint64_t>(d.n_embd)},
                  1, make_matrix_bytes(1, d.n_ff, d.n_embd, rng, 0.02f));
    gw.add_tensor("blk.0.attn_conv_base", {static_cast<uint64_t>(4 * d.n_embd)}, 0, conv_base);
    gw.add_tensor("blk.0.attn_conv_proj.weight", {static_cast<uint64_t>(d.n_embd), 1664u},
                  12, make_matrix_bytes(12, d.n_embd, 1664, rng, 0.01f));
    gw.add_tensor("blk.0.ffn_conv_base", {static_cast<uint64_t>(4 * d.n_embd)}, 0, conv_base);
    gw.add_tensor("blk.0.ffn_conv_proj.weight", {static_cast<uint64_t>(d.n_embd), 1664u},
                  12, make_matrix_bytes(12, d.n_embd, 1664, rng, 0.01f));
    gw.write_to(path);
}

static void write_synthetic_cvec_gguf(const std::filesystem::path& path, int n_embd,
                                      const std::vector<int>& layers, uint64_t seed,
                                      const char* arch = "controlvector") {
    SplitMix64 rng(seed);
    GgufWriter gw;
    gw.add_str("general.architecture", arch);
    gw.add_str("controlvector.model_hint", "muse-glimmer");
    for (int l : layers) {
        std::vector<float> v(static_cast<size_t>(n_embd));
        for (float& x : v) x = rng.uniform(-1.0f, 1.0f);
        std::vector<uint8_t> bytes(v.size() * sizeof(float));
        std::memcpy(bytes.data(), v.data(), bytes.size());
        gw.add_tensor("direction." + std::to_string(l),
                      {static_cast<uint64_t>(n_embd)}, 0, bytes);
    }
    gw.write_to(path);
}

static int count_diffs_bits(const float* a, const float* b, int n) {
    int diffs = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
    }
    return diffs;
}

// ============================================================================
// Test 1: SWA future-row causal leak + multi-KV wraparound
// ============================================================================
static void run_causal_leak_kernel_case(KvMode mode, int pos0, int sw_win, int kv_cap, int num_splits) {
    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int head_dim = 128;
    constexpr int T = 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int n_out = T * n_head * head_dim;

    SplitMix64 rng(0x51A00001ULL ^ (static_cast<uint64_t>(pos0) << 16) ^
                   (static_cast<uint64_t>(static_cast<int>(mode)) << 8));

    std::vector<float> h_q(n_out), h_k(T * n_kv * head_dim), h_v0(T * n_kv * head_dim), h_v1(T * n_kv * head_dim);
    std::vector<float> h_qn(head_dim, 1.0f), h_kn(head_dim, 1.0f);
    for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);
    for (float& x : h_k) x = rng.uniform(-0.5f, 0.5f);
    for (int i = 0; i < n_kv * head_dim; ++i) {
        const float v = rng.uniform(-0.8f, 0.8f);
        h_v0[i] = v;
        h_v1[i] = v;
    }
    // Vary ONLY V[pos0 + 1] (row 1): 0 in run 0, non-zero in run 1.
    for (int i = 0; i < n_kv * head_dim; ++i) {
        h_v0[n_kv * head_dim + i] = 0.0f;
        h_v1[n_kv * head_dim + i] = rng.uniform(0.5f, 1.5f);
    }

    DeviceBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v0.size()), d_qn(head_dim), d_kn(head_dim);
    DeviceBuf<float> d_out0(n_out), d_out1(n_out);
    DeviceBuf<float> d_po(static_cast<size_t>(T) * n_head * num_splits * head_dim);
    DeviceBuf<float> d_pm(static_cast<size_t>(T) * n_head * num_splits);
    DeviceBuf<float> d_pl(static_cast<size_t>(T) * n_head * num_splits);
    DeviceBuf<int> d_pos(1);
    d_qn.upload(h_qn);
    d_kn.upload(h_kn);

    // Pre-fill ring slots [0..pos0) using the real write kernels.
    std::vector<float> h_pf_k(static_cast<size_t>(pos0) * n_kv * head_dim);
    std::vector<float> h_pf_v(static_cast<size_t>(pos0) * n_kv * head_dim);
    for (float& x : h_pf_k) x = rng.uniform(-0.5f, 0.5f);
    for (float& x : h_pf_v) x = rng.uniform(-0.5f, 0.5f);
    // Also build a variant mutating the oldest required live slot for row 0 (abs_pos = pos0 - sw_win + 1).
    std::vector<float> h_pf_v_oldest = h_pf_v;
    const int oldest_live_pos = pos0 - sw_win + 1;
    CHECK_TRUE(oldest_live_pos >= 0 && oldest_live_pos < pos0, "Invalid oldest_live_pos");
    for (int i = 0; i < n_kv * head_dim; ++i) {
        h_pf_v_oldest[static_cast<size_t>(oldest_live_pos) * n_kv * head_dim + i] = 8.0f;
    }
    DeviceBuf<float> d_pf_k(h_pf_k.size()), d_pf_v(h_pf_v.size());
    d_pf_k.upload(h_pf_k);

    const int zero_pos = 0;
    const dim3 g1(n_kv, (T + 1) / 2, num_splits);
    const dim3 g2(n_head, T);
    std::vector<float> out0, out1, out_oldest;
    DeviceBuf<float> d_out_oldest(n_out);

    if (mode == KvMode::Fp16) {
        const size_t kv_elems = static_cast<size_t>(kv_cap) * n_kv * head_dim;
        DeviceBuf<__half> ck(kv_elems), cv(kv_elems);
        auto run_once = [&](const std::vector<float>& hpfv, const std::vector<float>& hv, DeviceBuf<float>& d_out) {
            ck.zero();
            cv.zero();
            d_pf_v.upload(hpfv);
            d_pos.upload(&zero_pos, 1);
            kern::k_qk_norm_rope_kv<<<dim3(n_kv, pos0), head_dim / 2>>>(
                nullptr, d_pf_k.ptr, d_pf_v.ptr, d_qn.ptr, d_kn.ptr,
                ck.ptr, cv.ptr, d_pos.ptr, kv_cap,
                n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, kv_cap);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            d_q.upload(h_q);
            d_k.upload(h_k);
            d_v.upload(hv);
            d_pos.upload(&pos0, 1);
            kern::k_qk_norm_rope_kv<<<dim3(n_head + n_kv, T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr,
                ck.ptr, cv.ptr, d_pos.ptr, kv_cap,
                n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, kv_cap);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_out.poison_nan();
            kern::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256>>>(
                d_q.ptr, ck.ptr, cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                d_pos.ptr, T, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale, num_splits);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(
                d_po.ptr, d_pm.ptr, d_pl.ptr, d_out.ptr, n_head, head_dim, num_splits);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        };
        run_once(h_pf_v, h_v0, d_out0);
        run_once(h_pf_v, h_v1, d_out1);
        run_once(h_pf_v_oldest, h_v0, d_out_oldest);
        out0 = d_out0.download();
        out1 = d_out1.download();
        out_oldest = d_out_oldest.download();
    } else if (mode == KvMode::Q8_0) {
        const size_t kv_bytes = static_cast<size_t>(kv_cap) * kern::kv8_stride(n_kv, head_dim);
        DeviceBuf<int8_t> ck(kv_bytes), cv(kv_bytes);
        auto run_once = [&](const std::vector<float>& hpfv, const std::vector<float>& hv, DeviceBuf<float>& d_out) {
            ck.zero();
            cv.zero();
            d_pf_v.upload(hpfv);
            d_pos.upload(&zero_pos, 1);
            kern::k_qk_norm_rope_kv8<<<dim3(n_kv, pos0), head_dim / 2>>>(
                nullptr, d_pf_k.ptr, d_pf_v.ptr, d_qn.ptr, d_kn.ptr,
                ck.ptr, cv.ptr, d_pos.ptr,
                n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, kv_cap);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            d_q.upload(h_q);
            d_k.upload(h_k);
            d_v.upload(hv);
            d_pos.upload(&pos0, 1);
            kern::k_qk_norm_rope_kv8<<<dim3(n_head + n_kv, T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr,
                ck.ptr, cv.ptr, d_pos.ptr,
                n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, kv_cap);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_out.poison_nan();
            kern::k_gqa_attention_q8_split_s1<2, false><<<g1, 256>>>(
                d_q.ptr, ck.ptr, cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                d_pos.ptr, T, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale, num_splits);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(
                d_po.ptr, d_pm.ptr, d_pl.ptr, d_out.ptr, n_head, head_dim, num_splits);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        };
        run_once(h_pf_v, h_v0, d_out0);
        run_once(h_pf_v, h_v1, d_out1);
        run_once(h_pf_v_oldest, h_v0, d_out_oldest);
        out0 = d_out0.download();
        out1 = d_out1.download();
        out_oldest = d_out_oldest.download();
    } else {
        const bool is_q5 = (mode == KvMode::Q5_0);
        const size_t kv_bytes = static_cast<size_t>(kv_cap) * kern::kvq_stride(n_kv, head_dim, is_q5);
        DeviceBuf<uint8_t> ck(kv_bytes), cv(kv_bytes);
        auto run_once = [&](const std::vector<float>& hpfv, const std::vector<float>& hv, DeviceBuf<float>& d_out) {
            ck.zero();
            cv.zero();
            d_pf_v.upload(hpfv);
            d_pos.upload(&zero_pos, 1);
            if (is_q5) {
                kern::k_qk_norm_rope_kvq<true><<<dim3(n_kv, pos0), head_dim / 2>>>(
                    nullptr, d_pf_k.ptr, d_pf_v.ptr, d_qn.ptr, d_kn.ptr,
                    ck.ptr, cv.ptr, d_pos.ptr,
                    n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, kv_cap);
            } else {
                kern::k_qk_norm_rope_kvq<false><<<dim3(n_kv, pos0), head_dim / 2>>>(
                    nullptr, d_pf_k.ptr, d_pf_v.ptr, d_qn.ptr, d_kn.ptr,
                    ck.ptr, cv.ptr, d_pos.ptr,
                    n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, kv_cap);
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            d_q.upload(h_q);
            d_k.upload(h_k);
            d_v.upload(hv);
            d_pos.upload(&pos0, 1);
            d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_out.poison_nan();
            if (is_q5) {
                kern::k_qk_norm_rope_kvq<true><<<dim3(n_head + n_kv, T), head_dim / 2>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr,
                    ck.ptr, cv.ptr, d_pos.ptr,
                    n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, kv_cap);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                kern::k_gqa_attention_kvq_split_s1<true, 2, false><<<g1, 256>>>(
                    d_q.ptr, ck.ptr, cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                    d_pos.ptr, T, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale, num_splits);
            } else {
                kern::k_qk_norm_rope_kvq<false><<<dim3(n_head + n_kv, T), head_dim / 2>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr,
                    ck.ptr, cv.ptr, d_pos.ptr,
                    n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, kv_cap);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                kern::k_gqa_attention_kvq_split_s1<false, 2, false><<<g1, 256>>>(
                    d_q.ptr, ck.ptr, cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                    d_pos.ptr, T, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale, num_splits);
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(
                d_po.ptr, d_pm.ptr, d_pl.ptr, d_out.ptr, n_head, head_dim, num_splits);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        };
        run_once(h_pf_v, h_v0, d_out0);
        run_once(h_pf_v, h_v1, d_out1);
        run_once(h_pf_v_oldest, h_v0, d_out_oldest);
        out0 = d_out0.download();
        out1 = d_out1.download();
        out_oldest = d_out_oldest.download();
    }

    check_all_finite(out0, "SWA causal leak out0");
    check_all_finite(out1, "SWA causal leak out1");
    check_all_finite(out_oldest, "SWA causal leak out_oldest");
    const int row_elems = n_head * head_dim;
    const int row0_diffs = count_diffs_bits(out0.data(), out1.data(), row_elems);
    const int row1_diffs = count_diffs_bits(out0.data() + row_elems, out1.data() + row_elems, row_elems);
    const int oldest_diffs = count_diffs_bits(out0.data(), out_oldest.data(), row_elems);
    CHECK_EQ(row0_diffs, 0, "SWA causal leak detected on row 0");
    CHECK_TRUE(row1_diffs > 0, "Non-tautology check failed: varying V[pos0+1] did not affect row 1");
    CHECK_TRUE(oldest_diffs > 0, "Oldest required live slot mutation did not affect row 0");
}

static void run_gqa4_swa_isolation_case(int kv_len, int sw_win, int kv_cap, int num_splits) {
    constexpr int n_head = 32;
    constexpr int n_kv = 8;
    constexpr int head_dim = 128;
    constexpr int T = 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int n_out = T * n_head * head_dim;
    const size_t kv_elems = static_cast<size_t>(kv_cap) * n_kv * head_dim;

    SplitMix64 rng(0xD5A00001ULL ^ static_cast<uint64_t>(kv_len));
    std::vector<float> h_q(n_out);
    std::vector<__half> h_k(kv_elems), h_v(kv_elems);
    for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);
    for (size_t i = 0; i < kv_elems; ++i) {
        h_k[i] = __float2half_rn(rng.uniform(-0.5f, 0.5f));
        h_v[i] = __float2half_rn(rng.uniform(-0.5f, 0.5f));
    }

    DeviceBuf<float> d_q(n_out), d_out_base(n_out), d_out_mut(n_out);
    DeviceBuf<__half> d_k(kv_elems), d_v(kv_elems);
    DeviceBuf<float> d_po(static_cast<size_t>(T) * n_head * num_splits * head_dim);
    DeviceBuf<float> d_pm(static_cast<size_t>(T) * n_head * num_splits);
    DeviceBuf<float> d_pl(static_cast<size_t>(T) * n_head * num_splits);
    DeviceBuf<int> d_kv_len(1);
    d_q.upload(h_q);
    d_k.upload(h_k);
    d_kv_len.upload(&kv_len, 1);

    auto run_once = [&](const std::vector<__half>& hv, DeviceBuf<float>& d_out) {
        d_v.upload(hv);
        d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_out.poison_nan();
        kern::k_gqa4_attention_fp16_split_s1<false><<<dim3(n_kv, (T + 1) / 2, num_splits), 256>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
            d_kv_len.ptr, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale, num_splits);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        kern::k_gqa_attention_q8_split_s2<<<dim3(n_head, T), 128>>>(
            d_po.ptr, d_pm.ptr, d_pl.ptr, d_out.ptr, n_head, head_dim, num_splits);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    };

    run_once(h_v, d_out_base);
    const auto base = d_out_base.download();
    check_all_finite(base, "DFlash-2 GQA-4 base");

    // Mutate an evicted slot (abs_pos = kv_len - sw_win - 1) and verify 0 components change.
    const int evicted_slot = ((kv_len - sw_win - 1) % kv_cap + kv_cap) % kv_cap;
    auto h_v_ev = h_v;
    for (int i = 0; i < n_kv * head_dim; ++i) {
        h_v_ev[static_cast<size_t>(evicted_slot) * n_kv * head_dim + i] = __float2half_rn(12.0f);
    }
    run_once(h_v_ev, d_out_mut);
    CHECK_EQ(count_diffs_bits(base.data(), d_out_mut.download().data(), n_out), 0,
             "DFlash-2 GQA-4 read evicted past ring slot");

    // Mutate an out-of-window future slot (abs_pos = kv_len) and verify 0 components change.
    const int future_slot = kv_len % kv_cap;
    auto h_v_fut = h_v;
    for (int i = 0; i < n_kv * head_dim; ++i) {
        h_v_fut[static_cast<size_t>(future_slot) * n_kv * head_dim + i] = __float2half_rn(-12.0f);
    }
    run_once(h_v_fut, d_out_mut);
    CHECK_EQ(count_diffs_bits(base.data(), d_out_mut.download().data(), n_out), 0,
             "DFlash-2 GQA-4 read future out-of-window ring slot");

    // Mutate the oldest required live slot (abs_pos = kv_len - sw_win) and verify finite change.
    const int oldest_live_slot = ((kv_len - sw_win) % kv_cap + kv_cap) % kv_cap;
    auto h_v_old = h_v;
    for (int i = 0; i < n_kv * head_dim; ++i) {
        h_v_old[static_cast<size_t>(oldest_live_slot) * n_kv * head_dim + i] = __float2half_rn(7.5f);
    }
    run_once(h_v_old, d_out_mut);
    const auto out_old = d_out_mut.download();
    check_all_finite(out_old, "DFlash-2 GQA-4 oldest live slot mutation");
    CHECK_TRUE(count_diffs_bits(base.data(), out_old.data(), n_out) > 0,
               "DFlash-2 GQA-4 oldest required live slot mutation did not affect output");

    // Non-tautology: mutate an active in-window slot (abs_pos = kv_len - 1).
    const int live_slot = (kv_len - 1) % kv_cap;
    auto h_v_live = h_v;
    for (int i = 0; i < n_kv * head_dim; ++i) {
        h_v_live[static_cast<size_t>(live_slot) * n_kv * head_dim + i] = __float2half_rn(9.0f);
    }
    run_once(h_v_live, d_out_mut);
    const auto out_live = d_out_mut.download();
    check_all_finite(out_live, "DFlash-2 GQA-4 live slot mutation");
    CHECK_TRUE(count_diffs_bits(base.data(), out_live.data(), n_out) > 0,
               "DFlash-2 GQA-4 non-tautology check failed");
}

static void test_swa_causal_leak_and_wraparound(const TempDir& tmp) {
    constexpr int W = 16;
    constexpr int kv_cap = 32;
    for (KvMode mode : {KvMode::Fp16, KvMode::Q8_0, KvMode::Q5_0, KvMode::Q4_0}) {
        run_causal_leak_kernel_case(mode, W, W, kv_cap, 8);
        run_causal_leak_kernel_case(mode, kv_cap, W, kv_cap, 8);
    }
    // DFlash-2 GQA-4 non-causal SWA isolation pre-wrap and post-wrap.
    run_gqa4_swa_isolation_case(W + 2, W, kv_cap, 8);
    run_gqa4_swa_isolation_case(kv_cap + 2, W, kv_cap, 8);

    // Full synthetic 4-layer GGUF across all 4 KV modes past pos=16 and pos=32.
    SynthTargetSpec spec;
    spec.n_layers = 4;
    spec.n_embd = 256;
    spec.n_ff = 512;
    spec.n_head = 2;
    spec.n_kv = 2;
    spec.head_dim = 128;
    spec.vocab = 256;
    spec.sw_win = 16;
    spec.mat_type = 1;
    const auto gguf_path = tmp.path / "target_4l_swa16.gguf";
    write_synthetic_target_gguf(gguf_path, spec);

    std::vector<int32_t> prompt(36);
    for (int i = 0; i < 36; ++i) prompt[i] = (i * 7 + 3) % (spec.vocab - 4);
    SampleOptions greedy;
    greedy.temperature = 0.0f;

    for (KvMode mode : {KvMode::Fp16, KvMode::Q8_0, KvMode::Q5_0, KvMode::Q4_0}) {
        GlimmerEngine eng_batch(gguf_path.string(), "", 1, 256, mode);
        GlimmerEngine eng_step(gguf_path.string(), "", 1, 256, mode);
        RunStats st_batch{}, st_step{};
        const auto out_batch = eng_batch.generate(prompt, 8, greedy, false, st_batch);

        // Step-by-step 1-token prefill across pos=16 and pos=32, then generate 8 tokens.
        for (int i = 0; i < static_cast<int>(prompt.size()) - 1; ++i) {
            eng_step.prefill_tokens(&prompt[i], 1, i);
        }
        const auto out_step = eng_step.generate(
            {prompt.back()}, 8, greedy, false, st_step, nullptr,
            static_cast<int>(prompt.size()) - 1);
        CHECK_EQ(out_batch.size(), out_step.size(), "KV mode output length mismatch");
        for (size_t i = 0; i < out_batch.size(); ++i) {
            CHECK_EQ(out_batch[i], out_step[i],
                     "Multi-token prefill diverged from 1-tok step-by-step past pos=16/32");
        }
    }

    // Verify sw_win == 0 normalizes to full context (matches explicit full-context reference)
    // and sw_win < 0 is rejected cleanly.
    {
        SynthTargetSpec sw0_spec = spec;
        sw0_spec.sw_win = 0;
        SynthTargetSpec full_spec = spec;
        full_spec.sw_win = 256; // >= max_ctx=256 -> full context
        const auto p0 = tmp.path / "target_sw_0.gguf";
        const auto pf = tmp.path / "target_sw_full.gguf";
        write_synthetic_target_gguf(p0, sw0_spec);
        write_synthetic_target_gguf(pf, full_spec);
        GlimmerEngine eng0(p0.string(), "", 1, 256, KvMode::Fp16);
        GlimmerEngine engf(pf.string(), "", 1, 256, KvMode::Fp16);
        CHECK_EQ(eng0.impl_->target_sw_win, 0, "sw_win == 0 must normalize target_sw_win to 0");
        CHECK_EQ(eng0.impl_->target_swa_ring_cap, 0, "sw_win == 0 must disable ring wraparound");
        RunStats st0{}, stf{};
        const auto out0 = eng0.generate(prompt, 4, greedy, false, st0);
        const auto outf = engf.generate(prompt, 4, greedy, false, stf);
        CHECK_EQ(static_cast<int>(out0.size()), 4, "sw_win == 0 normalization failed");
        CHECK_TRUE(out0 == outf, "sw_win == 0 greedy output must match full-context reference");
    }
    {
        SynthTargetSpec sw_spec = spec;
        sw_spec.sw_win = -1;
        const auto p = tmp.path / "target_sw_neg1.gguf";
        write_synthetic_target_gguf(p, sw_spec);
        bool threw = false;
        try {
            GlimmerEngine eng(p.string(), "", 1, 256, KvMode::Fp16);
        } catch (const std::exception& e) {
            threw = (std::string(e.what()).find("non-negative target sliding_window") != std::string::npos);
        }
        CHECK_TRUE(threw, "sw_win < 0 must throw descriptive error");
    }

    std::printf("[PASS] test_swa_causal_leak_and_wraparound\n");
}

static void test_slot_cache_swap_budget(const TempDir& tmp) {
    const auto path = tmp.path / "slot_cache.gguf";
    write_synthetic_target_gguf(path, SynthTargetSpec{});
    GlimmerEngineOptions opt{};
    opt.target_gguf = path.string();
    opt.max_context = 512;
    opt.prefill_chunk = 256;
    opt.kv_mode = opt.swa_kv_mode = KvMode::Fp16;
    SampleOptions greedy;
    greedy.temperature = 0.0f;

    // Four FP16 layers at 4 KiB/token: A (640 KiB) and B (704 KiB) fit
    // separately in 1 MiB. Both must fit before we can park B while restoring A.
    std::vector<int32_t> a(160), b(176);
    for (int i = 0; i < 160; ++i) a[i] = (i * 5 + 1) % 200;
    for (int i = 0; i < 176; ++i) b[i] = (i * 7 + 3) % 200;
    for (int mib : {1, 2}) {
        opt.slot_cache_mib = mib;
        GlimmerEngine eng(opt);
        RunStats st{};
        const auto want_a = eng.generate(a, 1, greedy, true, st);
        const auto want_b = eng.generate(b, 1, greedy, true, st);
        CHECK_TRUE(eng.generate(a, 1, greedy, true, st) == want_a, "Restored A must match cold A");
        CHECK_EQ(st.cached_tokens, 159, "A must survive the swap");
        CHECK_TRUE(eng.generate(b, 1, greedy, true, st) == want_b, "Returning to B must match cold B");
        CHECK_EQ(st.cached_tokens, mib == 1 ? 0 : 175, "Only park B if it fits alongside A");
    }
    std::printf("[PASS] test_slot_cache_swap_budget\n");
}

// #12314: Multimodal expanded_ids parked by a text side-request must restore via prepare_cached_prefix!
static void test_12314_multimodal_slot_cache_restore(const TempDir& tmp) {
    const auto path = tmp.path / "slot_cache_mm.gguf";
    write_synthetic_target_gguf(path, SynthTargetSpec{});
    GlimmerEngineOptions opt{};
    opt.target_gguf = path.string();
    opt.max_context = 512;
    opt.prefill_chunk = 256;
    opt.kv_mode = opt.swa_kv_mode = KvMode::Fp16;
    opt.slot_cache_mib = 8;
    SampleOptions greedy;
    greedy.temperature = 0.0f;

    GlimmerEngine eng(opt);
    // Simulate a multimodal conversation with expanded sentinel IDs cached via generate_with_prefix_cache.
    std::vector<int32_t> mm_prompt(140);
    std::vector<int32_t> mm_expanded(140);
    for (int i = 0; i < 140; ++i) {
        mm_prompt[i] = (i * 3 + 7) % 200;
        mm_expanded[i] = (i >= 20 && i < 36) ? (-500 - i) : mm_prompt[i];
    }
    RunStats st{};
    const auto out_t1 = eng.generate_with_prefix_cache(
        mm_prompt, 2, greedy, false, st, nullptr, -1, nullptr, nullptr, &mm_expanded);
    CHECK_TRUE(out_t1.size() == 2, "#12314 turn 1 generated");

    // Text-only side request arrives -> parks the multimodal conversation into HostSlotCache!
    std::vector<int32_t> side(40);
    for (int i = 0; i < 40; ++i) side[i] = (i * 11 + 5) % 200;
    const auto out_side = eng.generate(side, 1, greedy, true, st);
    CHECK_TRUE(out_side.size() == 1, "#12314 side request completed");

    // Multimodal turn 2 arrives -> prepare_cached_prefix MUST restore all 140 tokens from HostSlotCache!
    std::vector<int32_t> mm_expanded_t2 = mm_expanded;
    mm_expanded_t2.push_back(42);
    mm_expanded_t2.push_back(43);
    const int restored = eng.prepare_cached_prefix(
        mm_expanded_t2, true, [](int m) { return (m > 20 && m < 36) ? 20 : m; });
    CHECK_EQ(restored, 140, "#12314 prepare_cached_prefix must restore parked multimodal conversation");
    std::printf("[PASS] test_12314_multimodal_slot_cache_restore\n");
}

// E7: Mixed chunked prefill + active decode interleaving in multi-slot Glimmer!
static void test_e7_mixed_chunked_prefill_decode_interleave(const TempDir& tmp) {
    const auto path = tmp.path / "e7_interleave.gguf";
    write_synthetic_target_gguf(path, SynthTargetSpec{});
    GlimmerEngineOptions opt{};
    opt.target_gguf = path.string();
    opt.max_context = 1024;
    opt.prefill_chunk = 256;
    opt.parallel_slots = 2;
    opt.kv_mode = opt.swa_kv_mode = KvMode::Fp16;
    SampleOptions greedy;
    greedy.temperature = 0.0f;

    std::vector<int32_t> p0(32), p1(640);
    for (int i = 0; i < 32; ++i) p0[i] = (i * 5 + 2) % 200;
    for (int i = 0; i < 640; ++i) p1[i] = (i * 7 + 13) % 200;

    // Baseline: non-interleaved greedy outputs for p0 and p1.
    std::vector<int32_t> ref0, ref1;
    {
        GlimmerEngine eng_ref(opt);
        int32_t ft = 0; bool done = false; double pms = 0; int reused = 0; std::string err;
        CHECK_TRUE(eng_ref.batch_admit(0, p0, 6, greedy, ft, done, pms, reused, err), "E7 ref admit p0");
        ref0.push_back(ft);
        while (eng_ref.batch_active_count() > 0) {
            std::vector<BatchSlotStep> steps;
            CHECK_TRUE(eng_ref.batch_step(steps), "E7 ref step p0");
            for (const auto& s : steps) if (s.slot == 0) ref0.push_back(s.token_id);
        }
        CHECK_TRUE(eng_ref.batch_admit(1, p1, 4, greedy, ft, done, pms, reused, err), "E7 ref admit p1");
        ref1.push_back(ft);
        while (eng_ref.batch_active_count() > 0) {
            std::vector<BatchSlotStep> steps;
            CHECK_TRUE(eng_ref.batch_step(steps), "E7 ref step p1");
            for (const auto& s : steps) if (s.slot == 1) ref1.push_back(s.token_id);
        }
    }

    // Interleaved: admit p0 (slot 0 active), then admit long p1 (640 tok) with on_prefill_chunk stepping slot 0!
    {
        GlimmerEngine eng(opt);
        int32_t ft0 = 0, ft1 = 0; bool d0 = false, d1 = false; double pms = 0; int reused = 0; std::string err;
        CHECK_TRUE(eng.batch_admit(0, p0, 6, greedy, ft0, d0, pms, reused, err), "E7 admit p0");
        std::vector<int32_t> got0 = {ft0}, got1;
        int interleaved_ticks = 0;
        CHECK_TRUE(eng.batch_admit(1, p1, 4, greedy, ft1, d1, pms, reused, err,
            [&](int /*done*/, int /*total*/) {
                std::vector<BatchSlotStep> steps;
                if (eng.batch_step(steps) && !steps.empty()) {
                    ++interleaved_ticks;
                    for (const auto& s : steps) if (s.slot == 0) got0.push_back(s.token_id);
                }
            }), "E7 interleaved admit p1");
        got1.push_back(ft1);
        CHECK_TRUE(interleaved_ticks >= 2, "E7 must interleave >= 2 decode ticks during 640-tok prefill");
        while (eng.batch_active_count() > 0) {
            std::vector<BatchSlotStep> steps;
            CHECK_TRUE(eng.batch_step(steps), "E7 drain remaining steps");
            for (const auto& s : steps) {
                if (s.slot == 0) got0.push_back(s.token_id);
                if (s.slot == 1) got1.push_back(s.token_id);
            }
        }
        CHECK_TRUE(got0 == ref0, "E7 interleaved slot 0 tokens must match non-interleaved reference bit-for-bit");
        CHECK_TRUE(got1 == ref1, "E7 interleaved slot 1 tokens must match non-interleaved reference bit-for-bit");
    }
    std::printf("[PASS] test_e7_mixed_chunked_prefill_decode_interleave\n");
}

// ============================================================================
// Test 2 & 3: Prefix-reuse eviction + real target+draft loader (selector_rank=65)
// ============================================================================
static void test_prefix_eviction_and_loader(const TempDir& tmp) {
    // Part A: Target SWA ring eviction (max_ctx=2560, sw_win=16 -> ring_cap=2048).
    {
        SynthTargetSpec spec;
        spec.n_layers = 4;
        spec.n_embd = 256;
        spec.n_ff = 512;
        spec.n_head = 2;
        spec.n_kv = 2;
        spec.head_dim = 128;
        spec.vocab = 256;
        spec.sw_win = 16;
        spec.mat_type = 1;
        const auto p = tmp.path / "target_evict.gguf";
        write_synthetic_target_gguf(p, spec);

        GlimmerEngineOptions eopt{};
        eopt.target_gguf = p.string();
        eopt.max_context = 2560;
        eopt.kv_mode = KvMode::Fp16;
        eopt.prefill_chunk = 256; // ensure compact SWA ring (16 + 256 < 2560) triggers eviction deterministically
        GlimmerEngine eng(eopt);
        SampleOptions greedy;
        greedy.temperature = 0.0f;

        std::vector<int32_t> prefix(24);
        for (int i = 0; i < 24; ++i) prefix[i] = (i * 5 + 1) % 200;
        std::vector<int32_t> turn2 = prefix;
        turn2.push_back(42);
        turn2.push_back(43);

        RunStats st1{}, st2{}, st_fresh{};
        (void)eng.generate(prefix, 4, greedy, true, st1);
        CHECK_EQ(st1.cached_tokens, 0, "First turn should have 0 cached tokens");
        const auto out_reuse = eng.generate(turn2, 4, greedy, true, st2);
        CHECK_TRUE(st2.cached_tokens > 0, "Prefix reuse within window must have cached_tokens > 0");

        // Fresh reference for turn2.
        GlimmerEngine eng_ref(p.string(), "", 1, 2560, KvMode::Fp16);
        const auto out_fresh = eng_ref.generate(turn2, 4, greedy, false, st_fresh);
        CHECK_TRUE(out_reuse == out_fresh, "Prefix reuse tokens must match fresh prefill");

        // Advance past physical SWA ring capacity (2048) to trigger eviction.
        std::vector<int32_t> long_prompt = prefix;
        long_prompt.resize(2080);
        for (int i = 24; i < 2080; ++i) long_prompt[i] = (i * 11 + 7) % 200;
        RunStats st_long{}, st_evicted{}, st_unckpt{};
        (void)eng.generate(long_prompt, 1, greedy, true, st_long);

        // Rollback to pos 500 (evicted from live ring, shares base checkpoint @ 24):
        // #11759 SwaCheckpointRange::best_match clamps cleanly to the 24-token checkpoint (never 500!)
        // and produces bit-exact output vs fresh prefill.
        std::vector<int32_t> mid_turn(long_prompt.begin(), long_prompt.begin() + 500);
        mid_turn.push_back(99);
        RunStats st_mid_fresh{};
        const auto out_mid_fresh = eng_ref.generate(mid_turn, 4, greedy, false, st_mid_fresh);
        const auto out_mid_evict = eng.generate(mid_turn, 4, greedy, true, st_unckpt);
        CHECK_EQ(st_unckpt.cached_tokens, 24, "Evicted mid-turn sharing base checkpoint must clamp to checkpoint anchor (24)");
        CHECK_TRUE(out_mid_evict == out_mid_fresh, "Checkpoint-clamped post-eviction output must match fresh prefill");

        // Re-evict and test a completely uncheckpointed diverged prompt -> must reset cached_tokens to 0.
        (void)eng.generate(long_prompt, 1, greedy, true, st_long);
        std::vector<int32_t> diverged_turn = mid_turn;
        diverged_turn[0] = (diverged_turn[0] + 1) % 200;
        RunStats st_div{};
        (void)eng.generate(diverged_turn, 2, greedy, true, st_div);
        CHECK_EQ(st_div.cached_tokens, 0, "Completely uncheckpointed prompt must reset cached_tokens to 0");

        // Re-evict and roll back to the checkpointed base prefix (24 tokens): #11615 2-slot host-RAM SWA checkpoint
        // preserves base prefix across ring eviction with bit-exact output!
        (void)eng.generate(long_prompt, 1, greedy, true, st_long);
        const auto out_after_evict = eng.generate(turn2, 4, greedy, true, st_evicted);
        CHECK_TRUE(st_evicted.cached_tokens == 24 || st_evicted.cached_tokens == 0,
                   "Evicted rollback to base prefix must restore checkpoint (24) or reset to 0");
        CHECK_TRUE(out_after_evict == out_fresh, "Post-eviction output must match fresh prefill");
    }

    // Part B: Real end-to-end target + draft GGUF with unaligned selector_rank=65 + draft eviction.
    const auto tgt_path = tmp.path / "target_5l_6656.gguf";
    const auto dft_path = tmp.path / "draft_1l_rank65.gguf";
    SynthTargetSpec ts;
    ts.n_layers = 5;
    ts.n_embd = 6656;
    ts.n_ff = 256;
    ts.n_head = 2;
    ts.n_kv = 2;
    ts.head_dim = 128;
    ts.vocab = 64;
    ts.sw_win = 16;
    ts.mat_type = 12; // Q4_K
    write_synthetic_target_gguf(tgt_path, ts);

    SynthDraftSpec ds;
    ds.n_embd = 6656;
    ds.n_ff = 256;
    ds.n_head = 2;
    ds.n_kv = 2;
    ds.head_dim = 128;
    ds.vocab = 64;
    ds.sw_win = 16;
    ds.selector_rank = 65; // unaligned mod 32
    write_synthetic_draft_gguf(dft_path, ds);

    {
        GlimmerEngineOptions dopt{};
        dopt.target_gguf = tgt_path.string();
        dopt.draft_gguf = dft_path.string();
        dopt.max_context = 2560;
        dopt.kv_mode = KvMode::Fp16;
        dopt.prefill_chunk = 256; // exercise multi-chunk skipped-tap draft KV floor deterministically
        // Keep T=24 checkpoint and T=256 fresh chunks on exact FP32-accum BF16 prefill so bit-exact
        // KV/SWA rollback verification is not confounded by 4-bit NVFP4 variance across chunk sizes.
        dopt.prefill_fp8 = 0;
        GlimmerEngine eng(dopt);
        CHECK_TRUE(eng.draft_config().enabled, "Draft engine must be enabled");
        CHECK_EQ(eng.draft_config().selector_rank, 65, "Draft selector_rank must be 65");

        std::vector<int32_t> short_p(24);
        for (int i = 0; i < 24; ++i) short_p[i] = (i * 3 + 2) % 50;
        std::vector<int32_t> short_p2 = short_p;
        short_p2.push_back(7);
        short_p2.push_back(9);

        SampleOptions greedy;
        greedy.temperature = 0.0f;
        RunStats st1{}, st2{}, st_long{}, st_evict{}, st_fresh{};
        const auto gen1 = eng.generate(short_p, 8, greedy, true, st1);
        CHECK_TRUE(!gen1.empty(), "Target+draft generate() must emit tokens");
        for (int32_t t : gen1) CHECK_TRUE(t >= 0 && t < ts.vocab, "Drafted/verified token out of vocab");

        const auto gen2 = eng.generate(short_p2, 6, greedy, true, st2);
        CHECK_TRUE(st2.cached_tokens > 0, "Draft prefix reuse within window must have cached_tokens > 0");
        const auto gen_fresh = eng.generate(short_p2, 6, greedy, false, st_fresh);
        CHECK_TRUE(gen2 == gen_fresh, "Draft prefix reuse tokens must match fresh prefill");

        // Part B2 (#11186): Draft ring rollback while target SWA ring STILL covers short_p2!
        // target_swa_ring_cap = 16 + 256 = 272; draft_kv_ring_cap = 16 + 32 = 48.
        // Writing 120 tokens evicts draft KV (oldest = 72 > 24) while target SWA (oldest = 0) stays intact!
        {
            std::vector<int32_t> med_p = short_p;
            med_p.resize(120);
            for (int i = 24; i < 120; ++i) med_p[i] = (i * 5 + 3) % 50;
            RunStats st_med{}, st_rb{};
            (void)eng.generate(med_p, 2, greedy, true, st_med);
            const auto gen_rb = eng.generate(short_p2, 6, greedy, true, st_rb);
            CHECK_EQ(st_rb.cached_tokens, 24, "DFlash ring eviction must NOT wipe intact target prefix cache (#11186)");
            CHECK_TRUE(gen_rb == gen_fresh, "Post draft-rollback output must match fresh prefill bit-for-bit");
        }

        // Trigger full target SWA + draft eviction (1100 > target_swa_ring_cap = 272).
        std::vector<int32_t> long_p = short_p;
        long_p.resize(1100);
        for (int i = 24; i < 1100; ++i) long_p[i] = (i * 7 + 1) % 50;
        (void)eng.generate(long_p, 2, greedy, true, st_long);
        // Rollback to pos 500 sharing base checkpoint @ 24: #11759 best_match clamps cleanly to 24 (never 500)
        // and matches fresh prefill bit-for-bit!
        {
            std::vector<int32_t> mid_p(long_p.begin(), long_p.begin() + 500);
            mid_p.push_back(13);
            RunStats st_mf{}, st_me{};
            const auto gen_me = eng.generate(mid_p, 4, greedy, true, st_me);
            CHECK_EQ(st_me.cached_tokens, 24, "Evicted target SWA rollback sharing base checkpoint must clamp to 24");
            const auto gen_mf = eng.generate(mid_p, 4, greedy, false, st_mf);
            CHECK_TRUE(gen_me == gen_mf, "Checkpoint-clamped post target-eviction output must match fresh prefill");
        }
        // Re-evict and roll back to checkpointed base prefix (24 tokens): #11615 restores 24 tokens bit-exact!
        (void)eng.generate(short_p, 2, greedy, true, st1);
        (void)eng.generate(long_p, 2, greedy, true, st_long);
        const auto gen_after_df_evict = eng.generate(short_p2, 6, greedy, true, st_evict);
        CHECK_TRUE(st_evict.cached_tokens == 24 || st_evict.cached_tokens == 0,
                   "Target SWA ring eviction rollback to base prefix must restore checkpoint (24) or reset to 0");
        CHECK_TRUE(gen_after_df_evict == gen_fresh, "Post target-eviction output must match fresh prefill");

        // Part B3 (#11186): Single-GPU --parallel 2 solo GEN must reuse slot-0 prefix cache
        // across turns AND across 64-token page boundaries / rollbacks bit-for-bit!
        {
            GlimmerEngineOptions popt{};
            popt.target_gguf = (tmp.path / "target_evict.gguf").string();
            popt.max_context = 512;
            popt.kv_mode = KvMode::Fp16;
            popt.parallel_slots = 2;
            GlimmerEngine peng(popt);
            std::vector<int32_t> p80(80);
            for (int i = 0; i < 80; ++i) p80[i] = (i * 5 + 1) % 200;
            std::vector<int32_t> p82 = p80;
            p82.push_back(42);
            p82.push_back(43);
            std::vector<int32_t> p140 = p80;
            p140.resize(140);
            for (int i = 80; i < 140; ++i) p140[i] = (i * 9 + 3) % 200;

            RunStats ps1{}, ps2{}, ps140{}, ps_rb{}, psf{};
            (void)peng.generate(p80, 4, greedy, true, ps1);
            CHECK_EQ(ps1.cached_tokens, 0, "Parallel solo turn 1 cached_tokens == 0");
            const auto pgen2 = peng.generate(p82, 4, greedy, true, ps2);
            CHECK_EQ(ps2.cached_tokens, 80, "Parallel solo turn 2 must reuse multi-page slot-0 prefix cache (#11186)");
            // Rollback across page boundary (140 -> 80 tokens, still within SWA ring): must reuse 80 tokens!
            (void)peng.generate(p140, 2, greedy, true, ps140);
            CHECK_EQ(ps140.cached_tokens, 80, "Parallel solo turn 3 must reuse 80-tok prefix");
            const auto pgen_rb = peng.generate(p82, 4, greedy, true, ps_rb);
            CHECK_EQ(ps_rb.cached_tokens, 80, "Parallel solo rollback across page boundary must reuse 80-tok prefix (#11186)");
            const auto pgen_f = peng.generate(p82, 4, greedy, false, psf);
            CHECK_EQ(psf.cached_tokens, 0, "Parallel solo cache_prompt=false must have cached_tokens == 0");
            CHECK_TRUE(pgen2 == pgen_f, "Parallel solo prefix reuse must match fresh prefill bit-for-bit");
            CHECK_TRUE(pgen_rb == pgen_f, "Parallel solo rollback reuse must match fresh prefill bit-for-bit");
        }

        {
            GlimmerEngineOptions bopt{};
            bopt.target_gguf = (tmp.path / "target_evict.gguf").string();
            bopt.max_context = 1024; bopt.kv_mode = KvMode::Fp16; bopt.parallel_slots = 2; bopt.prefill_chunk = 256;
            GlimmerEngine beng(bopt);
            CHECK_EQ(beng.impl_->batch_swa_cap, 272, "Expected compact batch_swa_cap=272 for wraparound test");

            auto run_bgen = [&](int slot, const std::vector<int32_t>& prompt, int max_toks,
                                int& out_reused, bool reuse = true) -> std::vector<int32_t> {
                int32_t first = 0; bool done = false; double pms = 0.0; std::string err;
                CHECK_TRUE(beng.batch_admit(slot, prompt, max_toks, greedy, first, done, pms, out_reused, err, nullptr, reuse), err);
                std::vector<int32_t> out{first}; std::vector<BatchSlotStep> steps;
                while (!done && beng.batch_active_count() > 0) {
                    CHECK_TRUE(beng.batch_step(steps), "batch_step failed");
                    for (const auto& st : steps) if (st.slot == slot) { out.push_back(st.token_id); if (st.finished) done = true; }
                }
                return out;
            };
            auto run_pair = [&](GlimmerEngine& e, int s1, const std::vector<int32_t>& p1, int n1,
                                int s2, const std::vector<int32_t>& p2, int n2,
                                std::vector<int32_t>& o1, std::vector<int32_t>& o2, int& r1, int& r2) {
                int32_t f1 = 0, f2 = 0; bool d1 = false, d2 = false; double ms1 = 0, ms2 = 0; std::string err;
                CHECK_TRUE(e.batch_admit(s1, p1, n1, greedy, f1, d1, ms1, r1, err), err);
                CHECK_TRUE(e.batch_admit(s2, p2, n2, greedy, f2, d2, ms2, r2, err), err);
                o1 = {f1}; o2 = {f2}; std::vector<BatchSlotStep> steps;
                while (e.batch_active_count() > 0) {
                    CHECK_TRUE(e.batch_step(steps), "pair batch_step failed");
                    for (const auto& st : steps) (st.slot == s1 ? o1 : o2).push_back(st.token_id);
                }
            };
            auto cold_greedy = [&](const std::vector<int32_t>& prompt, int max_toks) -> std::vector<int32_t> {
                GlimmerEngine cref(bopt.target_gguf, "", 1, bopt.max_context, KvMode::Fp16);
                RunStats cst{}; return cref.generate(prompt, max_toks, greedy, false, cst);
            };
            auto make_seq = [](int n, int mul, int add, int mod = 200) {
                std::vector<int32_t> v(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = (i * mul + add) % mod;
                return v;
            };
            auto append_turn = [](std::vector<int32_t> base, const std::vector<int32_t>& gen, int32_t tag) {
                base.insert(base.end(), gen.begin(), gen.end()); base.push_back(tag); return base;
            };

            const auto short1 = make_seq(80, 5, 1);
            int r_s1 = -1, r_s2 = -1, r_no = -1, r_s3 = -1;
            const auto out_s1 = run_bgen(1, short1, 1, r_s1);
            CHECK_EQ(r_s1, 0, "Cold slot-1 max_tokens=1 must reuse 0");
            CHECK_EQ(static_cast<int>(out_s1.size()), 1, "max_tokens=1 must emit 1 token");
            const auto out_no = run_bgen(1, short1, 1, r_no, false);
            CHECK_EQ(r_no, 0, "cache_prompt=0 must skip retained prefix reuse");
            CHECK_EQ(out_no[0], out_s1[0], "cache_prompt=0 replay must match greedy token");
            std::vector<int32_t> short2 = short1; short2.push_back(out_s1[0]);
            const auto out_s2 = run_bgen(1, short2, 4, r_s2);
            CHECK_EQ(r_s2, static_cast<int>(short1.size()), "Slot-1 max_tokens=1 continuation must reuse full prompt (#12155)");
            CHECK_TRUE(out_s2 == cold_greedy(short2, 4), "Slot-1 max_tokens=1 continuation must match cold greedy");

            const auto short3 = append_turn(short2, out_s2, 17);
            const auto out_s3 = run_bgen(1, short3, 4, r_s3);
            CHECK_EQ(r_s3, static_cast<int>(short2.size() + out_s2.size()) - 1, "Slot-1 multi-turn reuse cap (#12155)");
            CHECK_TRUE(out_s3 == cold_greedy(short3, 4), "Slot-1 multi-turn continuation must match cold greedy");

            const auto long1 = make_seq(350, 11, 3);
            int r_l1 = -1, r_l2 = -1, r_lrb = -1, r_lev = -1;
            const auto out_l1 = run_bgen(1, long1, 4, r_l1);
            CHECK_EQ(r_l1, 0, "Cold long slot-1 must reuse 0");
            const auto long2 = append_turn(long1, out_l1, 29);
            const auto out_l2 = run_bgen(1, long2, 4, r_l2);
            CHECK_EQ(r_l2, static_cast<int>(long1.size() + out_l1.size()) - 1, "Wrapped SWA slot-1 turn 2 reuse (#12155)");
            CHECK_TRUE(out_l2 == cold_greedy(long2, 4), "Wrapped SWA slot-1 turn 2 must match cold greedy");
            std::vector<int32_t> long_rb(long2.begin(), long2.begin() + 320); long_rb.push_back(199); long_rb.push_back(198);
            const auto out_lrb = run_bgen(1, long_rb, 4, r_lrb);
            CHECK_EQ(r_lrb, 320, "Wrapped SWA self-rollback inside live window must reuse 320");
            CHECK_TRUE(out_lrb == cold_greedy(long_rb, 4), "Wrapped SWA self-rollback must match cold greedy");
            std::vector<int32_t> long_ev(long_rb.begin(), long_rb.begin() + 80); long_ev.push_back(197); long_ev.push_back(196);
            const auto out_lev = run_bgen(1, long_ev, 4, r_lev);
            CHECK_EQ(r_lev, 0, "Prefix diverging before inherited wrapped SWA oldest must reuse 0");
            CHECK_TRUE(out_lev == cold_greedy(long_ev, 4), "Evicted wrapped SWA fallback must match cold greedy");
            const auto chat1 = make_seq(350, 13, 7), side_req = make_seq(80, 3, 150);
            RunStats c3a{}, c3d{}, c0b{};
            const auto out_3a = beng.generate(chat1, 8, greedy, true, c3a, [](const std::vector<int32_t>&) { return false; });
            CHECK_EQ(static_cast<int>(out_3a.size()), 1, "3a solo stop must emit 1 token");
            std::vector<int32_t> chat1_cont = chat1; chat1_cont.push_back(out_3a[0]);
            std::vector<int32_t> chat_gen, side_gen; int r_3b = -1, r_3c = -1, r_0a = -1;
            run_pair(beng, 1, chat1_cont, 4, 0, side_req, 3, chat_gen, side_gen, r_3b, r_3c);
            CHECK_EQ(r_3b, static_cast<int>(chat1.size()), "3b BGEN 1 must reuse stopped solo prefix (#12155)");
            CHECK_EQ(r_3c, 0, "3c unrelated side request must reuse 0");
            const auto chat2 = append_turn(chat1_cont, chat_gen, 31);
            const auto out_3d = beng.generate(chat2, 4, greedy, true, c3d);
            CHECK_EQ(c3d.cached_tokens, static_cast<int>(chat1_cont.size() + chat_gen.size()) - 1, "3d solo adopt (#12155)");
            CHECK_TRUE(out_3d == cold_greedy(chat2, 4), "3d solo GEN continuation must match cold greedy");
            const auto chat3 = append_turn(chat2, out_3d, 37);
            const auto out_0a = run_bgen(0, chat3, 3, r_0a);
            CHECK_EQ(r_0a, static_cast<int>(chat2.size() + out_3d.size()) - 1, "BGEN 0 must reuse solo slot cache");
            CHECK_TRUE(out_0a == cold_greedy(chat3, 3), "BGEN 0 from solo slot must match cold greedy");
            const auto chat4 = append_turn(chat3, out_0a, 41);
            const auto out_0b = beng.generate(chat4, 3, greedy, true, c0b);
            CHECK_EQ(c0b.cached_tokens, static_cast<int>(chat3.size() + out_0a.size()) - 1, "Solo reuse BGEN 0");
            CHECK_TRUE(out_0b == cold_greedy(chat4, 3), "Solo GEN from BGEN 0 must match cold greedy");
            {
                auto& fl = beng.impl_->kv_pool.free_list;
                std::vector<int32_t> stashed;
                while (fl.size() > 1) { stashed.push_back(fl.back()); fl.pop_back(); }
                const auto big_new = make_seq(600, 17, 19); int r_evict = -1;
                const auto out_ev = run_bgen(0, big_new, 2, r_evict);
                CHECK_EQ(r_evict, 0, "Unrelated tight-pool admit must reuse 0");
                CHECK_EQ(beng.impl_->kv_pool.active_pages[1], 0, "Tight-pool admit must evict idle retained slot 1");
                CHECK_TRUE(beng.impl_->batch_slots_state[1].all_tokens.empty(), "Evicted slot 1 must clear history");
                CHECK_TRUE(out_ev == cold_greedy(big_new, 2), "Tight-pool admit must match cold greedy");
                fl.insert(fl.end(), stashed.begin(), stashed.end());
            }

            {
                const auto p64 = make_seq(64, 9, 5);
                int r_p1 = -1, r_p2 = -1, r_act = -1;
                const auto out_p1 = run_bgen(0, p64, 1, r_p1);
                int32_t a_tok = 0; bool a_done = false; double a_ms = 0.0; std::string a_err;
                CHECK_TRUE(beng.batch_admit(1, side_req, 4, greedy, a_tok, a_done, a_ms, r_act, a_err, nullptr, false), a_err);
                CHECK_TRUE(!a_done, "slot 1 must remain active for full-pool replay check");
                auto& fl = beng.impl_->kv_pool.free_list;
                beng.impl_->kv_pool.evict_idle_cached(beng.impl_->kv_pool.total_pages + 1, 0);
                std::vector<int32_t> stashed(fl.begin(), fl.end());
                fl.clear();
                const uint64_t ev_before = beng.impl_->kv_pool.evicted_pages;
                const auto out_p2 = run_bgen(0, p64, 1, r_p2);
                CHECK_EQ(beng.impl_->kv_pool.evicted_pages, ev_before, "Replay must unpin sole radix page, not evict idle");
                CHECK_EQ(r_p2, 63, "Full-pool 64-tok replay must reuse 63 tokens");
                CHECK_EQ(out_p2[0], out_p1[0], "Full-pool 64-tok replay must match greedy token");
                beng.invalidate_cache();
                CHECK_TRUE(beng.impl_->batch_slots_state[0].all_tokens.empty() && beng.impl_->batch_slots_state[0].pos == 0, "invalidate_cache idle slot 0");
                CHECK_TRUE(beng.impl_->batch_slots_state[1].active, "invalidate_cache active slot 1");
                beng.batch_cancel(1);
                fl.insert(fl.end(), stashed.begin(), stashed.end());
                int r_i0 = -1, r_i1 = -1, r_i2 = -1;
                (void)run_bgen(0, p64, 1, r_i0); (void)run_bgen(1, short1, 1, r_i1);
                beng.invalidate_cache();
                std::vector<int32_t> p64_ext = p64; p64_ext.push_back(7);
                RunStats inv_st{};
                (void)beng.generate(p64_ext, 1, greedy, true, inv_st);
                CHECK_EQ(inv_st.cached_tokens, 0, "solo generate must not reuse invalidated slot 0");
                (void)run_bgen(1, short2, 1, r_i2);
                CHECK_EQ(r_i2, 0, "batch_admit must not reuse invalidated slot 1");
            }

            {
                auto make_shared = [&](int n, int hdr, int mul, int add) {
                    auto v = make_seq(n, mul, add);
                    for (int i = 0; i < hdr; ++i) v[static_cast<size_t>(i)] = (i * 3 + 1) % 50;
                    return v;
                };
                auto check_side_solo = [&](int main_slot, int sub_slot, int mm, int ma, int sm, int sa) {
                    const auto main1 = make_shared(350, 40, mm, ma), sub1 = make_shared(110, 40, sm, sa);
                    RunStats rs1{}, rs_sub{}, rs_main{};
                    const auto part = beng.generate(main1, 6, greedy, true, rs1, [](const std::vector<int32_t>&) { return false; });
                    CHECK_EQ(static_cast<int>(part.size()), 1, "Moved main stop must emit 1 token");
                    std::vector<int32_t> moved = main1; moved.push_back(part[0]);
                    std::vector<int32_t> mgen, sgen; int mr = -1, sr = -1;
                    run_pair(beng, main_slot, moved, 4, sub_slot, sub1, 4, mgen, sgen, mr, sr);
                    CHECK_EQ(mr, static_cast<int>(main1.size()), "Moved main chat must reuse solo prefix");
                    const auto sub2 = append_turn(sub1, sgen, 45);
                    const auto sout = beng.generate(sub2, 4, greedy, true, rs_sub);
                    CHECK_EQ(beng.impl_->solo_slot, sub_slot, "Solo side chat t2 must switch to its slot");
                    CHECK_EQ(rs_sub.cached_tokens, static_cast<int>(sub1.size() + sgen.size()) - 1, "Solo side chat t2 reuse");
                    CHECK_TRUE(sout == cold_greedy(sub2, 4), "Solo side chat t2 must match cold greedy");
                    const auto main2 = append_turn(moved, mgen, 46);
                    const auto mout = beng.generate(main2, 4, greedy, true, rs_main);
                    CHECK_EQ(beng.impl_->solo_slot, main_slot, "Solo main t3 must switch to main_slot");
                    CHECK_EQ(rs_main.cached_tokens, static_cast<int>(moved.size() + mgen.size()) - 1, "Solo main t3 survival (#12181)");
                    CHECK_TRUE(mout == cold_greedy(main2, 4), "Solo main t3 must match cold greedy");
                    CHECK_EQ(beng.prepare_cached_prefix(append_turn(main2, mout, 47), true),
                             static_cast<int>(main2.size() + mout.size()) - 1, "prepare_cached_prefix must check solo_slot pages");
                };
                check_side_solo(0, 1, 17, 19, 23, 29);
                check_side_solo(1, 0, 31, 37, 41, 43);

                GlimmerEngine feng(bopt);
                const auto fm1 = make_shared(125, 64, 47, 53), fs1 = make_shared(120, 64, 59, 61);
                RunStats fr1{}, frs{}, fr2{};
                const auto fmo1 = feng.generate(fm1, 4, greedy, true, fr1);
                const auto fso1 = feng.generate(fs1, 4, greedy, true, frs);
                CHECK_EQ(feng.impl_->solo_slot, 1, "64-of-128 divergent solo must fork into empty slot 1");
                CHECK_EQ(frs.cached_tokens, 64, "Sequential shared-header solo must CoW-fork 64 tokens");
                CHECK_TRUE(fso1 == cold_greedy(fs1, 4), "Sequential CoW-forked solo must match cold greedy");
                const auto fm2 = append_turn(fm1, fmo1, 48);
                const auto fmo2 = feng.generate(fm2, 4, greedy, true, fr2);
                CHECK_EQ(feng.impl_->solo_slot, 0, "Main chat turn 2 must switch back to demoted slot 0");
                CHECK_EQ(fr2.cached_tokens, static_cast<int>(fm1.size() + fmo1.size()) - 1, "Demoted main chat survival");
                CHECK_TRUE(fmo2 == cold_greedy(fm2, 4), "Demoted main chat continuation must match cold greedy");

                feng.batch_cancel(0); feng.batch_cancel(1);
                const auto e0 = make_seq(64, 5, 11), e1 = make_seq(520, 7, 17);
                int32_t ef0 = 0, ef1 = 0; bool ed0 = false, ed1 = false; double ems = 0.0; int er = 0; std::string eerr;
                CHECK_TRUE(feng.batch_admit(0, e0, 4, greedy, ef0, ed0, ems, er, eerr), eerr);
                int64_t admit_pages_seen = -1; bool e0_oom_len = false;
                CHECK_TRUE(feng.batch_admit(1, e1, 3, greedy, ef1, ed1, ems, er, eerr, [&](int, int) {
                    if (admit_pages_seen >= 0) return;
                    feng.impl_->kv_pool.evict_idle_cached(feng.impl_->kv_pool.total_pages + 1, 0);
                    auto saved = std::move(feng.impl_->kv_pool.free_list);
                    std::vector<BatchSlotStep> st; (void)feng.batch_step(st);
                    e0_oom_len = (st.size() == 1 && st[0].slot == 0 && st[0].finished && st[0].finish_reason == "length" && st[0].generated == 1);
                    feng.batch_cancel(1); admit_pages_seen = feng.impl_->kv_pool.active_pages[1];
                    feng.impl_->kv_pool.free_list.insert(feng.impl_->kv_pool.free_list.end(), saved.begin(), saved.end());
                }, false), eerr);
                std::vector<int32_t> e1_out{ef1}; std::vector<BatchSlotStep> est;
                while (feng.batch_active_count() > 0 && feng.batch_step(est)) for (const auto& s : est) if (s.slot == 1) e1_out.push_back(s.token_id);
                CHECK_TRUE(e0_oom_len && admit_pages_seen == 4, "E7 interleaved OOM step must finish slot 0 and keep admitting slot pages");
                CHECK_TRUE(e1_out == cold_greedy(e1, 3), "E7 protected admitting slot must match cold greedy");
            }

            {
                GlimmerEngineOptions bdopt = bopt;
                bdopt.target_gguf = tgt_path.string();
                bdopt.draft_gguf = dft_path.string();
                GlimmerEngine bdeng(bdopt);
                const auto dchat = make_seq(350, 3, 2, 50), dsub = make_seq(80, 7, 11, 50);
                RunStats ds1{}, ds2{}, ds3{};
                const auto d_stop = bdeng.generate(dchat, 6, greedy, true, ds1, [](const std::vector<int32_t>&) { return false; });
                CHECK_EQ(static_cast<int>(d_stop.size()), 1, "DFlash 3a stop must emit 1 token");
                std::vector<int32_t> dchat_b = dchat; dchat_b.push_back(d_stop[0]);
                std::vector<int32_t> dgen1, dsub_gen; int dr1 = -1, dr0 = -1;
                run_pair(bdeng, 1, dchat_b, 3, 0, dsub, 2, dgen1, dsub_gen, dr1, dr0);
                CHECK_EQ(dr1, static_cast<int>(dchat.size()), "DFlash 3b must reuse solo slot 0");
                CHECK_EQ(static_cast<int>(dgen1.size()), 3, "DFlash 3b tokens"); CHECK_EQ(static_cast<int>(dsub_gen.size()), 2, "DFlash 3c tokens");
                const auto dchat2 = append_turn(dchat_b, dgen1, 13);
                const auto d_out2 = bdeng.generate(dchat2, 6, greedy, true, ds2);
                const int expected_d_cached = static_cast<int>(dchat_b.size() + dgen1.size()) - 1;
                CHECK_EQ(expected_d_cached, 353, "Unexpected DFlash 3d cached boundary");
                CHECK_EQ(ds2.cached_tokens, expected_d_cached, "DFlash 3d solo GEN must adopt retained slot-1 cache");
                CHECK_EQ(bdeng.impl_->draft_kv_valid_from, static_cast<int64_t>(expected_d_cached), "DFlash 3d draft floor");
                const auto dsub2 = append_turn(dsub, dsub_gen, 14);
                const auto dsub_out2 = bdeng.generate(dsub2, 3, greedy, true, ds3);
                CHECK_EQ(ds3.cached_tokens, static_cast<int>(dsub.size() + dsub_gen.size()) - 1, "DFlash solo switch to slot 0");
                CHECK_EQ(bdeng.impl_->draft_kv_valid_from, static_cast<int64_t>(ds3.cached_tokens), "DFlash slot-0 draft floor");
                GlimmerEngine bmatch(bdopt);
                bmatch.prefill_tokens(dchat2.data(), 350, 0);
                for (int p = 350; p <= 352; ++p) bmatch.prefill_tokens(dchat2.data() + p, 1, p);
                RunStats dstep_st{};
                const auto d_match = bmatch.generate({dchat2[353], dchat2[354]}, 6, greedy, false, dstep_st, nullptr, 353);
                CHECK_TRUE(d_out2 == d_match, "DFlash 3d solo GEN continuation must match exact-boundary fresh greedy");
                bmatch.invalidate_cache();
                bmatch.prefill_tokens(dsub2.data(), 79, 0);
                for (int p = 79; p <= 80; ++p) bmatch.prefill_tokens(dsub2.data() + p, 1, p);
                const auto dsub_match = bmatch.generate({dsub2[81], dsub2[82]}, 3, greedy, false, dstep_st, nullptr, 81);
                CHECK_TRUE(dsub_out2 == dsub_match, "DFlash solo switch to slot 0 must match exact-boundary fresh greedy");
            }
        }

        // Also exercise non-zero temperature (live Leviathan path with DFlash-2 draft).
        SampleOptions sampled;
        sampled.temperature = 0.8f;
        sampled.top_k = 16;
        sampled.top_p = 0.9f;
        sampled.seed = 14275320ULL;
        RunStats st_samp{};
        const auto gen_s = eng.generate(short_p, 8, sampled, false, st_samp);
        CHECK_TRUE(!gen_s.empty(), "Sampled DFlash-2 generate() must emit tokens");
        for (int32_t t : gen_s) CHECK_TRUE(t >= 0 && t < ts.vocab, "Sampled token out of vocab");
    }

    // Part C: Negative loader rejection tests.
    auto expect_throw = [](const auto& fn, const std::string& substr, const std::string& label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception& e) {
            threw = true;
            const std::string msg = e.what();
            CHECK_TRUE(msg.find(substr) != std::string::npos,
                       label + " unexpected error message: " + msg);
        }
        CHECK_TRUE(threw, label + " should have thrown");
    };

    // C1: mismatched token_embd width [32, 64] when n_embd=64.
    {
        SynthTargetSpec bad;
        bad.n_layers = 1;
        bad.n_embd = 64;
        bad.n_ff = 64;
        bad.n_head = 1;
        bad.n_kv = 1;
        bad.head_dim = 64;
        bad.vocab = 64;
        bad.embd_w_override = 32;
        const auto p = tmp.path / "bad_embd_w.gguf";
        write_synthetic_target_gguf(p, bad);
        expect_throw([&]() { GlimmerEngine e(p.string(), "", 1, 64, KvMode::Fp16); },
                     "token_embd.weight", "mismatched token_embd width");
    }
    // C2: rank-3 token_embd rejected; rank-4 with trailing unit dims {64,64,1,1} accepted.
    {
        SynthTargetSpec bad;
        bad.n_layers = 1;
        bad.n_embd = 64;
        bad.n_ff = 64;
        bad.n_head = 1;
        bad.n_kv = 1;
        bad.head_dim = 64;
        bad.vocab = 64;
        bad.rank3_embd = true;
        const auto p = tmp.path / "bad_embd_rank3.gguf";
        write_synthetic_target_gguf(p, bad);
        expect_throw([&]() { GlimmerEngine e(p.string(), "", 1, 64, KvMode::Fp16); },
                     "2D matrix", "rank-3 token_embd");
    }
    {
        SynthTargetSpec good4;
        good4.n_layers = 1;
        good4.n_embd = 256;
        good4.n_ff = 256;
        good4.n_head = 2;
        good4.n_kv = 2;
        good4.head_dim = 128;
        good4.vocab = 64;
        good4.sw_win = 16;
        good4.mat_type = 1;
        good4.rank4_unit_embd = true;
        const auto p = tmp.path / "good_embd_rank4_unit.gguf";
        write_synthetic_target_gguf(p, good4);
        GlimmerEngine eng(p.string(), "", 1, 64, KvMode::Fp16);
        SampleOptions greedy;
        greedy.temperature = 0.0f;
        RunStats st{};
        const auto out = eng.generate({1, 2, 3, 4}, 4, greedy, false, st);
        CHECK_EQ(static_cast<int>(out.size()), 4, "rank-4 unit-dim token_embd generate length mismatch");
        for (int32_t t : out) CHECK_TRUE(t >= 0 && t < good4.vocab, "rank-4 unit-dim token out of vocab");
    }
    // C3: F16 selector tables auto-convert cleanly to BF16; unsupported qtype rejected.
    {
        SynthDraftSpec conv_d = ds;
        conv_d.sel_pred_type = 1; // F16 converts to BF16 cleanly
        conv_d.sel_succ_type = 1;
        const auto p = tmp.path / "conv_draft_sel_f16.gguf";
        write_synthetic_draft_gguf(p, conv_d);
        GlimmerEngine eng_conv(tgt_path.string(), p.string(), 1, 256, KvMode::Fp16);
        SampleOptions greedy;
        greedy.temperature = 0.0f;
        RunStats st{};
        const auto out = eng_conv.generate({1, 2, 3, 4}, 4, greedy, false, st);
        CHECK_EQ(static_cast<int>(out.size()), 4, "F16->BF16 converted selector generate length mismatch");
    }

    // Part D: Wide-q execution (H=256, FF=512, q_dim=2048).
    {
        SynthTargetSpec wq;
        wq.n_layers = 2;
        wq.n_embd = 256;
        wq.n_ff = 512;
        wq.n_head = 16; // 16 * 128 = 2048
        wq.n_kv = 2;
        wq.head_dim = 128;
        wq.vocab = 256;
        wq.sw_win = 16;
        wq.mat_type = 1;
        const auto p = tmp.path / "target_wide_q.gguf";
        write_synthetic_target_gguf(p, wq);
        GlimmerEngine eng(p.string(), "", 1, 128, KvMode::Fp16);
        SampleOptions greedy;
        greedy.temperature = 0.0f;
        RunStats st{};
        const auto out = eng.generate({1, 2, 3, 4, 5, 6, 7, 8}, 6, greedy, false, st);
        CHECK_EQ(static_cast<int>(out.size()), 6, "Wide-q generate length mismatch");
        for (int32_t t : out) CHECK_TRUE(t >= 0 && t < wq.vocab, "Wide-q token out of vocab");
    }

    std::printf("[PASS] test_prefix_eviction_and_loader\n");
}

// ============================================================================
// Test 4: Selector & TopK-16 edge cases (1-stage and 2-stage)
// ============================================================================
static void run_topk_and_selector_case(
    const std::vector<float>& row_logits,
    const std::vector<uint16_t>& pred_bf16,
    const std::vector<uint16_t>& succ_bf16,
    const std::vector<float>& gate_f32,
    int vocab, int rank, bool use_two_stage,
    std::vector<kern::DraftCand>& out_cands_row0,
    uint8_t& out_cnt_row0,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_q_row0) {
    constexpr int kRows = 15;
    constexpr int kSplits = 16;
    std::vector<float> logits(static_cast<size_t>(kRows) * vocab);
    for (int r = 0; r < kRows; ++r) {
        std::memcpy(logits.data() + static_cast<size_t>(r) * vocab,
                    row_logits.data(), static_cast<size_t>(vocab) * sizeof(float));
    }

    DeviceBuf<float> d_logits(logits.size());
    DeviceBuf<kern::DraftCand> d_part(kRows * kSplits * 16), d_cands(kRows * 16);
    DeviceBuf<uint8_t> d_part_cnt(kRows * kSplits), d_cnt(kRows);
    DeviceBuf<__nv_bfloat16> d_pred(pred_bf16.size()), d_succ(succ_bf16.size());
    DeviceBuf<float> d_gate(gate_f32.size()), d_q(kRows * 16);
    DeviceBuf<int32_t> d_ids(16), d_anchor(1);

    d_logits.upload(logits);
    d_pred.upload(reinterpret_cast<const __nv_bfloat16*>(pred_bf16.data()), pred_bf16.size());
    d_succ.upload(reinterpret_cast<const __nv_bfloat16*>(succ_bf16.data()), succ_bf16.size());
    d_gate.upload(gate_f32);
    const int32_t anchor = 0;
    d_anchor.upload(&anchor, 1);

    if (use_two_stage) {
        kern::k_topk16_s1<<<dim3(kSplits, kRows), 256>>>(d_logits.ptr, d_part.ptr, d_part_cnt.ptr, vocab, kSplits);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        kern::k_topk16_s2<<<kRows, 32>>>(d_part.ptr, d_part_cnt.ptr, d_cands.ptr, kSplits, vocab, d_cnt.ptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
    } else {
        kern::k_topk16<<<kRows, 256>>>(d_logits.ptr, d_cands.ptr, vocab, d_cnt.ptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
    }
    kern::k_dflash_selector_chain15<<<1, 512>>>(
        d_pred.ptr, d_succ.ptr, d_cands.ptr, d_gate.ptr,
        d_ids.ptr, d_q.ptr, d_anchor.ptr, rank, vocab, d_cnt.ptr);
    GLIMMER_CUDA_CHECK(cudaGetLastError());
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

    const auto cands = d_cands.download();
    const auto cnts = d_cnt.download();
    const auto ids = d_ids.download();
    const auto qs = d_q.download();
    out_cands_row0.assign(cands.begin(), cands.begin() + 16);
    out_cnt_row0 = cnts[0];
    out_ids = ids;
    out_q_row0.assign(qs.begin(), qs.begin() + 16);
}

static void test_selector_and_topk16_edges() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    constexpr int kRank = 32;

    for (bool two_stage : {false, true}) {
        // 4a. All-NaN logits -> {-inf, 0}, cnt=0, q=0.0 across all 16 lanes.
        {
            const int vocab = 64;
            std::vector<float> logits(vocab, qnan);
            std::vector<uint16_t> pred(static_cast<size_t>(vocab) * kRank, 0);
            std::vector<uint16_t> succ(static_cast<size_t>(vocab) * kRank, 0);
            std::vector<float> gate(15 * kRank, 0.0f);
            std::vector<kern::DraftCand> c;
            uint8_t cnt = 255;
            std::vector<int32_t> ids;
            std::vector<float> q;
            run_topk_and_selector_case(logits, pred, succ, gate, vocab, kRank, two_stage, c, cnt, ids, q);
            CHECK_EQ(static_cast<int>(cnt), 0, "All-NaN topk16 cnt must be 0");
            for (int k = 0; k < 16; ++k) {
                CHECK_TRUE(c[k].score == ninf && c[k].id == 0, "All-NaN slot must be {-inf, 0}");
                CHECK_EQ(q[k], 0.0f, "All-NaN selector q must be 0.0 across all 16 lanes");
            }
            CHECK_EQ(ids[1], 0, "All-NaN selector output ID must be 0");
        }

        // 4b. 15 finite + NaN / -inf -> exact candidate set, uniqueness, winner, per-lane q.
        {
            const int vocab = 64;
            std::vector<float> logits(vocab, qnan);
            std::vector<int> expected_ids(15);
            for (int i = 0; i < 15; ++i) {
                expected_ids[i] = i * 3 + 1;
                logits[expected_ids[i]] = 10.0f - static_cast<float>(i);
            }
            std::vector<uint16_t> pred(static_cast<size_t>(vocab) * kRank, 0);
            std::vector<uint16_t> succ(static_cast<size_t>(vocab) * kRank, 0);
            std::vector<float> gate(15 * kRank, 0.0f);
            std::vector<kern::DraftCand> c;
            uint8_t cnt = 0;
            std::vector<int32_t> ids;
            std::vector<float> q;
            run_topk_and_selector_case(logits, pred, succ, gate, vocab, kRank, two_stage, c, cnt, ids, q);
            CHECK_EQ(static_cast<int>(cnt), 15, "15-finite topk16 cnt must be 15");
            for (int k = 0; k < 15; ++k) {
                CHECK_TRUE(std::isfinite(c[k].score), "Expected finite score in slots 0..14");
                CHECK_TRUE(c[k].id != INT32_MAX && c[k].id >= 0 && c[k].id < vocab, "No sentinel ID allowed");
                CHECK_EQ(c[k].id, expected_ids[k], "15-finite exact candidate ID order mismatch");
                CHECK_EQ(c[k].score, 10.0f - static_cast<float>(k), "15-finite exact candidate score mismatch");
                for (int j = k + 1; j < 15; ++j) {
                    CHECK_TRUE(c[k].id != c[j].id, "Duplicate candidate ID in TopK-16");
                }
            }
            CHECK_TRUE(c[15].score == ninf && c[15].id == 0, "Empty slot 15 must be {-inf, 0}");
            CHECK_EQ(ids[1], expected_ids[0], "15-finite zero-gate winning ID mismatch");
            for (int k = 0; k < 16; ++k) {
                CHECK_EQ(q[k], (k == 0) ? 1.0f : 0.0f, "15-finite per-lane q mismatch");
            }
        }

        // 4e. Distinct subsequent chain rows (rows 0, 1, and 14) with non-zero bilinear rerank.
        {
            constexpr int kRows = 15;
            constexpr int kSplits = 16;
            const int vocab = 32;
            std::vector<float> logits(static_cast<size_t>(kRows) * vocab, ninf);
            for (int r = 0; r < kRows; ++r) {
                // Base logits favor token 2 on every row; bilinear rerank flips row 1 -> 5, row 14 -> 9.
                logits[static_cast<size_t>(r) * vocab + 2] = 1.0f;
                logits[static_cast<size_t>(r) * vocab + 5] = 0.5f;
                logits[static_cast<size_t>(r) * vocab + 9] = 0.5f;
            }
            // Row 0 chooses token 2 (zero gate); anchor = 0.
            // Row 1 has pred=2, gate[1,0]=1 -> prefers token 5 (succ[5,0]=4).
            // Row 14 has pred=2 (from row 13 zero gate), gate[14,1]=1 -> prefers token 9 (succ[9,1]=4).
            std::vector<uint16_t> pred(static_cast<size_t>(vocab) * kRank, 0);
            std::vector<uint16_t> succ(static_cast<size_t>(vocab) * kRank, 0);
            const uint16_t one_bf16 = f32_to_bf16_bits(1.0f);
            const uint16_t four_bf16 = f32_to_bf16_bits(4.0f);
            pred[2 * kRank + 0] = one_bf16;
            pred[2 * kRank + 1] = one_bf16;
            succ[5 * kRank + 0] = four_bf16;
            succ[9 * kRank + 1] = four_bf16;
            std::vector<float> gate(kRows * kRank, 0.0f);
            gate[1 * kRank + 0] = 1.0f;
            gate[14 * kRank + 1] = 1.0f;

            DeviceBuf<float> d_logits(logits.size()), d_gate(gate.size()), d_q(kRows * 16);
            DeviceBuf<kern::DraftCand> d_part(kRows * kSplits * 16), d_cands(kRows * 16);
            DeviceBuf<uint8_t> d_part_cnt(kRows * kSplits), d_cnt(kRows);
            DeviceBuf<__nv_bfloat16> d_pred(pred.size()), d_succ(succ.size());
            DeviceBuf<int32_t> d_ids(16), d_anchor(1);
            d_logits.upload(logits);
            d_pred.upload(reinterpret_cast<const __nv_bfloat16*>(pred.data()), pred.size());
            d_succ.upload(reinterpret_cast<const __nv_bfloat16*>(succ.data()), succ.size());
            d_gate.upload(gate);
            const int32_t anchor = 0;
            d_anchor.upload(&anchor, 1);

            if (two_stage) {
                kern::k_topk16_s1<<<dim3(kSplits, kRows), 256>>>(d_logits.ptr, d_part.ptr, d_part_cnt.ptr, vocab, kSplits);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                kern::k_topk16_s2<<<kRows, 32>>>(d_part.ptr, d_part_cnt.ptr, d_cands.ptr, kSplits, vocab, d_cnt.ptr);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            } else {
                kern::k_topk16<<<kRows, 256>>>(d_logits.ptr, d_cands.ptr, vocab, d_cnt.ptr);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            }
            kern::k_dflash_selector_chain15<<<1, 512>>>(
                d_pred.ptr, d_succ.ptr, d_cands.ptr, d_gate.ptr,
                d_ids.ptr, d_q.ptr, d_anchor.ptr, kRank, vocab, d_cnt.ptr);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            const auto cands = d_cands.download();
            const auto ids = d_ids.download();
            const auto qs = d_q.download();
            CHECK_EQ(ids[1], 2, "Chain row 0 expected ID 2");
            CHECK_EQ(ids[2], 5, "Chain row 1 expected reranked ID 5");
            CHECK_EQ(ids[15], 9, "Chain row 14 expected reranked ID 9");
            auto check_row_onehot = [&](int r, int expected_id, const char* label) {
                int win_lane = -1;
                for (int k = 0; k < 16; ++k) {
                    if (cands[r * 16 + k].id == expected_id) { win_lane = k; break; }
                }
                CHECK_TRUE(win_lane >= 0, std::string(label) + " missing expected winner lane");
                for (int k = 0; k < 16; ++k) {
                    CHECK_EQ(qs[r * 16 + k], (k == win_lane) ? 1.0f : 0.0f,
                             std::string(label) + " one-hot q mismatch");
                }
            };
            check_row_onehot(0, 2, "Chain row 0");
            check_row_onehot(1, 5, "Chain row 1");
            check_row_onehot(14, 9, "Chain row 14");
        }

        // 4c. [NaN, -inf, NaN, NaN] zero-gate -> ID 1, q[0] == 1.0.
        {
            const int vocab = 4;
            std::vector<float> logits = {qnan, ninf, qnan, qnan};
            std::vector<uint16_t> pred(static_cast<size_t>(vocab) * kRank, 0);
            std::vector<uint16_t> succ(static_cast<size_t>(vocab) * kRank, 0);
            std::vector<float> gate(15 * kRank, 0.0f);
            std::vector<kern::DraftCand> c;
            uint8_t cnt = 0;
            std::vector<int32_t> ids;
            std::vector<float> q;
            run_topk_and_selector_case(logits, pred, succ, gate, vocab, kRank, two_stage, c, cnt, ids, q);
            CHECK_EQ(static_cast<int>(cnt), 1, "[NaN,-inf,NaN,NaN] cnt must be 1");
            CHECK_EQ(c[0].id, 1, "[NaN,-inf,NaN,NaN] top candidate must be ID 1");
            CHECK_EQ(ids[1], 1, "[NaN,-inf,NaN,NaN] selector must pick ID 1");
            CHECK_EQ(q[0], 1.0f, "[NaN,-inf,NaN,NaN] q[0] must be 1.0");
            for (int k = 1; k < 16; ++k) CHECK_EQ(q[k], 0.0f, "Non-winning lanes must have q == 0.0");
        }

        // 4d. BF16 2^80 rerank-overflow -> ID 1 with matching one-hot q(1) == 1.0.
        {
            const int vocab = 4;
            const uint16_t pos_2_80 = f32_to_bf16_bits(std::ldexp(1.0f, 80));
            const uint16_t neg_2_80 = f32_to_bf16_bits(-std::ldexp(1.0f, 80));
            std::vector<float> logits = {qnan, 0.0f, 0.0f, 0.0f};
            std::vector<uint16_t> pred(static_cast<size_t>(vocab) * kRank, pos_2_80);
            std::vector<uint16_t> succ(static_cast<size_t>(vocab) * kRank, 0);
            // Alternate +2^80 / -2^80 so dot product produces (+inf) + (-inf) = NaN for all candidates.
            for (int tok = 0; tok < vocab; ++tok) {
                for (int k = 0; k < kRank; ++k) {
                    succ[tok * kRank + k] = (k & 1) ? neg_2_80 : pos_2_80;
                }
            }
            std::vector<float> gate(15 * kRank, 1.0f);
            std::vector<kern::DraftCand> c;
            uint8_t cnt = 0;
            std::vector<int32_t> ids;
            std::vector<float> q;
            run_topk_and_selector_case(logits, pred, succ, gate, vocab, kRank, two_stage, c, cnt, ids, q);
            CHECK_EQ(ids[1], 1, "BF16 2^80 rerank-overflow must fall back to valid ID 1");
            int lane_of_1 = -1;
            for (int k = 0; k < 16; ++k) {
                if (c[k].id == 1 && std::isfinite(c[k].score)) { lane_of_1 = k; break; }
            }
            CHECK_TRUE(lane_of_1 >= 0, "Expected ID 1 in topk candidates");
            for (int k = 0; k < 16; ++k) {
                CHECK_EQ(q[k], (k == lane_of_1) ? 1.0f : 0.0f, "One-hot q(1)=1.0 mismatch");
            }
        }
    }

    std::printf("[PASS] test_selector_and_topk16_edges\n");
}

// ============================================================================
// Test 5: Leviathan & ZE verify parity WITH AND WITHOUT live drafts
// ============================================================================
static void run_leviathan_one(const std::vector<float>& logits,
                              const int32_t* h_draft_ids,
                              const kern::DraftCand* h_cands,
                              const float* h_cand_q,
                              int top_k, float top_p, float min_p,
                              uint64_t seed, int32_t& out_id, int32_t& out_acc) {
    const int vocab = static_cast<int>(logits.size());
    const int rows = (h_draft_ids != nullptr) ? 2 : 1;
    std::vector<float> full(static_cast<size_t>(rows) * vocab, 0.0f);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(full.data() + static_cast<size_t>(r) * vocab, logits.data(),
                    static_cast<size_t>(vocab) * sizeof(float));
    }
    DeviceBuf<float> d_logits(full.size());
    DeviceBuf<int32_t> d_out(rows), d_acc(rows);
    DeviceBuf<int32_t> d_draft(h_draft_ids ? rows : 0);
    DeviceBuf<kern::DraftCand> d_cands(h_cands ? 16 : 0);
    DeviceBuf<float> d_cq(h_cand_q ? 16 : 0);
    d_logits.upload(full);
    if (h_draft_ids) d_draft.upload(h_draft_ids, rows);
    if (h_cands) d_cands.upload(h_cands, 16);
    if (h_cand_q) d_cq.upload(h_cand_q, 16);

    kern::k_verify_leviathan<<<rows, 256>>>(
        d_logits.ptr,
        h_draft_ids ? d_draft.ptr : nullptr,
        h_cands ? d_cands.ptr : nullptr,
        h_cand_q ? d_cq.ptr : nullptr,
        d_out.ptr, d_acc.ptr,
        vocab, 1.0f, top_k, top_p, min_p, seed, 1u);
    GLIMMER_CUDA_CHECK(cudaGetLastError());
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    out_id = d_out.download()[0];
    out_acc = d_acc.download()[0];
}

static void run_ze_one(const std::vector<float>& logits, const int32_t* h_draft_ids,
                       int top_k, float top_p, float min_p, uint64_t seed,
                       int32_t& out_id, int32_t& out_acc) {
    const int vocab = static_cast<int>(logits.size());
    const int rows = (h_draft_ids != nullptr) ? 2 : 1;
    std::vector<float> full(static_cast<size_t>(rows) * vocab, 0.0f);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(full.data() + static_cast<size_t>(r) * vocab, logits.data(),
                    static_cast<size_t>(vocab) * sizeof(float));
    }
    DeviceBuf<float> d_logits(full.size());
    DeviceBuf<int32_t> d_out(rows), d_acc(rows);
    DeviceBuf<int32_t> d_draft(h_draft_ids ? rows : 0);
    d_logits.upload(full);
    if (h_draft_ids) d_draft.upload(h_draft_ids, rows);

    kern::k_verify_exp_race<<<rows, 256>>>(
        d_logits.ptr,
        h_draft_ids ? d_draft.ptr : nullptr,
        d_out.ptr, d_acc.ptr,
        vocab, 1.0f, top_k, top_p, min_p, seed, 7ULL);
    GLIMMER_CUDA_CHECK(cudaGetLastError());
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    out_id = d_out.download()[0];
    out_acc = d_acc.download()[0];
}

static void test_verify_parity_with_and_without_drafts() {
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const std::vector<uint64_t> special_seeds = {14275320ULL, 16600942ULL, 1ULL, 42ULL, 99999ULL};

    // 5a. Live-draft Leviathan strict acceptance & Top-64 vs fallback residual CDF parity.
    {
        const int vocab = 96;
        std::vector<float> logits(vocab, ninf);
        const float vals[8] = {2.0f, 1.7f, 1.5f, 1.2f, 0.9f, 0.5f, 0.2f, -0.3f};
        const int ids8[8] = {3, 17, 29, 41, 55, 68, 79, 91};
        for (int i = 0; i < 8; ++i) logits[ids8[i]] = vals[i];

        std::vector<kern::DraftCand> cands(16, {ninf, -1});
        std::vector<float> cq(16, 0.0f);
        for (int i = 0; i < 8; ++i) {
            cands[i] = {vals[i], ids8[i]};
            cq[i] = 0.0f;
        }

        // Draft with p_x == 0 (token 0 has logit -inf) must NEVER be accepted.
        {
            int32_t draft[2] = {3, 0};
            cq[8] = 1.0f;
            cands[8] = {0.0f, 0};
            for (uint64_t s = 0; s < 64; ++s) {
                const uint64_t seed = (s < special_seeds.size()) ? special_seeds[s] : (1000ULL + s);
                int32_t id = -1, acc = -1;
                run_leviathan_one(logits, draft, cands.data(), cq.data(), 8, 1.0f, 0.0f, seed, id, acc);
                CHECK_EQ(acc, 0, "p_x == 0 draft must never be accepted (Top-64)");
                run_leviathan_one(logits, draft, cands.data(), cq.data(), 0, 1.0f, 0.0f, seed, id, acc);
                CHECK_EQ(acc, 0, "p_x == 0 draft must never be accepted (fallback)");
            }
            cq[8] = 0.0f;
            cands[8] = {ninf, -1};
        }

        // Draft with q_x == 0 (token 17 has positive p_x, zero q_x) must NEVER be accepted.
        {
            int32_t draft[2] = {3, 17};
            for (uint64_t s = 0; s < 64; ++s) {
                const uint64_t seed = (s < special_seeds.size()) ? special_seeds[s] : (2000ULL + s);
                int32_t id = -1, acc = -1;
                run_leviathan_one(logits, draft, cands.data(), cq.data(), 8, 1.0f, 0.0f, seed, id, acc);
                CHECK_EQ(acc, 0, "q_x == 0 draft must never be accepted (Top-64)");
                run_leviathan_one(logits, draft, cands.data(), cq.data(), 0, 1.0f, 0.0f, seed, id, acc);
                CHECK_EQ(acc, 0, "q_x == 0 draft must never be accepted (fallback)");
            }
        }

        // One-hot q(d)=1.0 on a valid draft token (ids8[1]=17): parity between Top-64 (K=8) and fallback (K=0).
        {
            int32_t draft[2] = {3, 17};
            cq[1] = 1.0f;
            int accepts = 0;
            for (uint64_t s = 0; s < 256; ++s) {
                const uint64_t seed = (s < special_seeds.size()) ? special_seeds[s] : (3000ULL + s * 37ULL);
                int32_t id_t = -1, acc_t = -1, id_f = -1, acc_f = -1;
                run_leviathan_one(logits, draft, cands.data(), cq.data(), 8, 1.0f, 0.0f, seed, id_t, acc_t);
                run_leviathan_one(logits, draft, cands.data(), cq.data(), 0, 1.0f, 0.0f, seed, id_f, acc_f);
                CHECK_EQ(id_t, id_f, "Live-draft one-hot Leviathan Top-64 vs fallback ID mismatch");
                CHECK_EQ(acc_t, acc_f, "Live-draft one-hot Leviathan Top-64 vs fallback accept mismatch");
                if (acc_t) {
                    CHECK_EQ(id_t, 17, "Accepted draft must emit drafted token");
                    ++accepts;
                }
            }
            CHECK_TRUE(accepts > 0 && accepts < 256, "Non-tautology: expected mix of accepts and rejects");
        }

        // Non-one-hot partial q with top_p=0.75: parity across 256 seeds including special seeds.
        {
            int32_t draft[2] = {3, 3};
            const float qv[8] = {0.55f, 0.15f, 0.10f, 0.05f, 0.05f, 0.04f, 0.03f, 0.03f};
            for (int i = 0; i < 8; ++i) cq[i] = qv[i];
            int ze_accepts = 0;
            for (uint64_t s = 0; s < 256; ++s) {
                const uint64_t seed = (s < special_seeds.size()) ? special_seeds[s] : (4000ULL + s * 17ULL);
                int32_t id_t = -1, acc_t = -1, id_f = -1, acc_f = -1;
                run_leviathan_one(logits, draft, cands.data(), cq.data(), 8, 0.75f, 0.0f, seed, id_t, acc_t);
                run_leviathan_one(logits, draft, cands.data(), cq.data(), 0, 0.75f, 0.0f, seed, id_f, acc_f);
                CHECK_EQ(id_t, id_f, "Live-draft partial-q Leviathan residual CDF ID mismatch");
                CHECK_EQ(acc_t, acc_f, "Live-draft partial-q Leviathan residual CDF accept mismatch");

                int32_t zid_t = -1, zacc_t = -1, zid_f = -1, zacc_f = -1;
                run_ze_one(logits, draft, 8, 0.75f, 0.0f, seed, zid_t, zacc_t);
                run_ze_one(logits, draft, 0, 0.75f, 0.0f, seed, zid_f, zacc_f);
                CHECK_EQ(zacc_t, (zid_t == draft[1]) ? 1 : 0, "ZE Top-64 independent acceptance oracle mismatch");
                CHECK_EQ(zacc_f, (zid_f == draft[1]) ? 1 : 0, "ZE fallback independent acceptance oracle mismatch");
                CHECK_EQ(zid_t, zid_f, "Live-draft ZE Top-64 vs fallback ID mismatch");
                CHECK_EQ(zacc_t, zacc_f, "Live-draft ZE Top-64 vs fallback accept mismatch");
                ze_accepts += zacc_t;
            }
            CHECK_TRUE(ze_accepts > 0 && ze_accepts < 256,
                       "Non-tautology: ZE live-draft sweep must observe both accepts and rejects");
        }
    }

    // 5b. No-draft invariance cases (Top-64 vs fallback across special seeds).
    auto check_nodraft_pair = [&](const std::vector<float>& logits, int k_a, int k_b,
                                  float top_p, const char* label) {
        for (uint64_t s = 0; s < 64; ++s) {
            const uint64_t seed = (s < special_seeds.size()) ? special_seeds[s] : (9000ULL + s * 13ULL);
            int32_t ia = -1, aa = -1, ib = -1, ab = -1;
            run_leviathan_one(logits, nullptr, nullptr, nullptr, k_a, top_p, 0.0f, seed, ia, aa);
            run_leviathan_one(logits, nullptr, nullptr, nullptr, k_b, top_p, 0.0f, seed, ib, ab);
            CHECK_EQ(aa, 0, std::string("Leviathan no-draft must report accept=0: ") + label);
            CHECK_EQ(ab, 0, std::string("Leviathan no-draft must report accept=0: ") + label);
            CHECK_EQ(ia, ib, std::string("Leviathan no-draft parity failed: ") + label);

            int32_t za = -1, zaa = -1, zb = -1, zab = -1;
            run_ze_one(logits, nullptr, k_a, top_p, 0.0f, seed, za, zaa);
            run_ze_one(logits, nullptr, k_b, top_p, 0.0f, seed, zb, zab);
            CHECK_EQ(zaa, 0, std::string("ZE no-draft must report accept=0: ") + label);
            CHECK_EQ(zab, 0, std::string("ZE no-draft must report accept=0: ") + label);
            CHECK_EQ(za, zb, std::string("ZE no-draft parity failed: ") + label);
        }
    };

    // [1] + [0]*65 + [-2] (vocab=67): verify K=65 strictly keeps [0..64], K=66 keeps [0..65],
    // and K=67 == K=0 (exact fallback parity across seeds).
    {
        std::vector<float> v(67, 0.0f);
        v[0] = 1.0f;
        v[66] = -2.0f;
        for (uint64_t s = 0; s < 64; ++s) {
            const uint64_t seed = (s < special_seeds.size()) ? special_seeds[s] : (8000ULL + s * 11ULL);
            int32_t id65 = -1, acc = 0, id66 = -1;
            run_leviathan_one(v, nullptr, nullptr, nullptr, 65, 1.0f, 0.0f, seed, id65, acc);
            CHECK_TRUE(id65 >= 0 && id65 < 65, "[1]+[0]*65+[-2] K=65 emitted excluded token");
            run_leviathan_one(v, nullptr, nullptr, nullptr, 66, 1.0f, 0.0f, seed, id66, acc);
            CHECK_TRUE(id66 >= 0 && id66 < 66, "[1]+[0]*65+[-2] K=66 emitted excluded token");
        }
        check_nodraft_pair(v, 67, 0, 1.0f, "[1]+[0]*65+[-2] K=67 vs 0");
    }
    // [0,0,0] (top_p=0.25) and [0,0,0,-100] (K=3 Top-64 vs K=0 fallback, top_p=0.25)
    check_nodraft_pair({0.0f, 0.0f, 0.0f}, 3, 0, 0.25f, "[0,0,0] top_p=0.25");
    check_nodraft_pair({0.0f, 0.0f, 0.0f, -100.0f}, 3, 0, 0.25f, "[0,0,0,-100] top_p=0.25");

    // Extreme-tail exact 256-bit top_p=0.5 cases: K=4 (Top-64) == K=0 (fallback).
    check_nodraft_pair({0.0f, 0.0f, -16.0f, -16.0f, ninf}, 4, 0, 0.5f, "[0,0,-16,-16,-inf] top_p=0.5");
    check_nodraft_pair({0.0f, 0.0f, -36.5f, -36.5f, ninf}, 4, 0, 0.5f, "[0,0,-36.5,-36.5,-inf] top_p=0.5");
    check_nodraft_pair({0.0f, 0.0f, -100.0f, -100.0f, ninf}, 4, 0, 0.5f, "[0,0,-100,-100,-inf] top_p=0.5");

    // [-inf, +inf] -> always ID 1.
    check_nodraft_pair({ninf, pinf}, 1, 0, 1.0f, "[-inf,+inf]");
    for (uint64_t seed : special_seeds) {
        int32_t id = -1, acc = 0;
        run_leviathan_one({ninf, pinf}, nullptr, nullptr, nullptr, 1, 1.0f, 0.0f, seed, id, acc);
        CHECK_EQ(id, 1, "[-inf,+inf] must always select token 1");
    }

    // [+inf, +inf, +inf] and [+inf, +inf, +inf, -inf] (K=3 Top-64 vs K=0 fallback).
    check_nodraft_pair({pinf, pinf, pinf}, 3, 0, 1.0f, "[+inf,+inf,+inf]");
    check_nodraft_pair({pinf, pinf, pinf, ninf}, 3, 0, 1.0f, "[+inf,+inf,+inf,-inf]");
    for (uint64_t seed : special_seeds) {
        int32_t id = -1, acc = 0;
        run_leviathan_one({pinf, pinf, pinf, ninf}, nullptr, nullptr, nullptr, 3, 1.0f, 0.0f, seed, id, acc);
        CHECK_TRUE(id >= 0 && id <= 2, "[+inf,+inf,+inf,-inf] must never emit -inf token 3");
    }

    std::printf("[PASS] test_verify_parity_with_and_without_drafts\n");
}

// ============================================================================
// Test 6: Kernel-vs-CPU FP64/FP32 reference parity + GLIMMER_NO_TC16 + ActBufFormat
// ============================================================================
static std::vector<float> cpu_dequant_q4k_mat(const std::vector<uint8_t>& raw, int N, int K) {
    std::vector<float> out(static_cast<size_t>(N) * K);
    const size_t row_b = static_cast<size_t>(K / 256) * 144;
    for (int r = 0; r < N; ++r) {
        const bool ok = strata::glimmer::dequant_row(
            12, raw.data() + r * row_b, out.data() + static_cast<size_t>(r) * K, K);
        CHECK_TRUE(ok, "cpu_dequant_q4k_mat failed");
    }
    return out;
}

static std::vector<float> cpu_dequant_q8_0_mat(const std::vector<uint8_t>& raw, int N, int K) {
    std::vector<float> out(static_cast<size_t>(N) * K);
    const size_t row_b = static_cast<size_t>(K / 32) * 34;
    for (int r = 0; r < N; ++r) {
        const bool ok = strata::glimmer::dequant_row(
            8, raw.data() + r * row_b, out.data() + static_cast<size_t>(r) * K, K);
        CHECK_TRUE(ok, "cpu_dequant_q8_0_mat failed");
    }
    return out;
}

static void check_matmul_parity(const std::vector<float>& w_f32, const std::vector<float>& x_f32,
                                const std::vector<float>& y_gpu, int T, int N, int K,
                                double max_abs_tol, double rel_rms_tol, const char* label) {
    double sum_err2 = 0.0, sum_ref2 = 0.0, max_abs = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += static_cast<double>(w_f32[static_cast<size_t>(n) * K + k]) *
                       static_cast<double>(x_f32[static_cast<size_t>(t) * K + k]);
            }
            const double got = static_cast<double>(y_gpu[static_cast<size_t>(t) * N + n]);
            const double err = std::fabs(got - ref);
            max_abs = std::max(max_abs, err);
            sum_err2 += err * err;
            sum_ref2 += ref * ref;
        }
    }
    const double rel_rms = (sum_ref2 > 0.0) ? std::sqrt(sum_err2 / sum_ref2) : std::sqrt(sum_err2);
    CHECK_TRUE(max_abs <= max_abs_tol && rel_rms <= rel_rms_tol,
               std::string(label) + " mismatch max_abs=" + std::to_string(max_abs) +
                   " rel_rms=" + std::to_string(rel_rms));
}

static void test_kernel_cpu_reference_parity(const TempDir& tmp, const cudaDeviceProp& prop) {
    SplitMix64 rng(0xFEEDFACE1234ULL);
    const bool has_tc16 = (prop.major > 7) || (prop.major == 7 && prop.minor >= 5);

    // 6a. k_rmsnorm_vec (T<=32 and T>32) + k_residual_rmsnorm_vec vs FP64 CPU reference.
    for (int T : {4, 40}) {
        constexpr int H = 512;
        constexpr float eps = 1e-5f;
        std::vector<float> h_x(T * H), h_res(T * H), h_br(T * H), h_w(H), h_pw(H), h_nw(H);
        for (float& v : h_x) v = rng.uniform(-2.0f, 2.0f);
        for (float& v : h_res) v = rng.uniform(-1.0f, 1.0f);
        for (float& v : h_br) v = rng.uniform(-1.0f, 1.0f);
        for (float& v : h_w) v = rng.uniform(0.5f, 1.5f);
        for (float& v : h_pw) v = rng.uniform(0.5f, 1.5f);
        for (float& v : h_nw) v = rng.uniform(0.5f, 1.5f);

        DeviceBuf<float> d_x(h_x.size()), d_w(H), d_y(h_x.size());
        DeviceBuf<float> d_res(h_res.size()), d_br(h_br.size()), d_pw(H), d_nw(H), d_on(h_res.size());
        d_x.upload(h_x); d_w.upload(h_w);
        d_res.upload(h_res); d_br.upload(h_br); d_pw.upload(h_pw); d_nw.upload(h_nw);

        d_y.poison_nan();
        d_on.poison_nan();
        const float post_eps = 1e-8f;
        kern::launch_rmsnorm(d_x.ptr, d_w.ptr, d_y.ptr, T, H, eps, nullptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        kern::launch_residual_rmsnorm(d_res.ptr, d_br.ptr, d_pw.ptr, d_nw.ptr, d_on.ptr, T, H, post_eps, eps, nullptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        const auto y_gpu = d_y.download();
        const auto res_gpu = d_res.download();
        const auto on_gpu = d_on.download();
        check_all_finite(y_gpu, "k_rmsnorm_vec output");
        check_all_finite(res_gpu, "k_residual_rmsnorm_vec residual");
        check_all_finite(on_gpu, "k_residual_rmsnorm_vec norm output");
        double max_rms_err = 0.0, max_res_err = 0.0, max_on_err = 0.0;
        for (int t = 0; t < T; ++t) {
            double sx = 0.0, sb = 0.0;
            for (int i = 0; i < H; ++i) {
                const double xv = h_x[t * H + i];
                const double bv = h_br[t * H + i];
                sx += xv * xv;
                sb += bv * bv;
            }
            const double xinv = 1.0 / std::sqrt(sx / H + eps);
            const double binv = 1.0 / std::sqrt(sb / H + post_eps);
            double sr = 0.0;
            std::vector<double> u(H);
            for (int i = 0; i < H; ++i) {
                const double yref = h_x[t * H + i] * xinv * h_w[i];
                max_rms_err = std::max(max_rms_err, std::fabs(y_gpu[t * H + i] - yref));
                u[i] = h_res[t * H + i] + h_br[t * H + i] * binv * h_pw[i];
                max_res_err = std::max(max_res_err, std::fabs(res_gpu[t * H + i] - u[i]));
                sr += u[i] * u[i];
            }
            const double rinv = 1.0 / std::sqrt(sr / H + eps);
            for (int i = 0; i < H; ++i) {
                const double oref = u[i] * rinv * h_nw[i];
                max_on_err = std::max(max_on_err, std::fabs(on_gpu[t * H + i] - oref));
            }
        }
        CHECK_TRUE(max_rms_err < 1e-5, "k_rmsnorm_vec error too large");
        CHECK_TRUE(max_res_err < 1e-5 && max_on_err < 1e-5, "k_residual_rmsnorm_vec error too large");
    }

    // 6b. k_quantize_q8_1 exact check (including zero block and clamped > 65504 block).
    {
        constexpr int n_blocks = 8;
        constexpr int n_total = n_blocks * 32;
        std::vector<float> h_x(n_total, 0.0f);
        for (int i = 0; i < 6 * 32; ++i) h_x[i] = rng.uniform(-3.0f, 3.0f);
        // Block 6 stays all zero; block 7 tests finite clamp > 65504.
        for (int j = 0; j < 32; ++j) h_x[7 * 32 + j] = (j & 1) ? 100000.0f : -100000.0f;

        DeviceBuf<float> d_x(n_total);
        DeviceBuf<kern::Q81BlockRaw> d_q(n_blocks);
        d_x.upload(h_x);
        kern::k_quantize_q8_1<<<(n_total + 255) / 256, 256>>>(d_x.ptr, d_q.ptr, n_total);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto q_gpu = d_q.download();
        for (int b = 0; b < n_blocks; ++b) {
            float amax = 0.0f, sum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = h_x[b * 32 + j];
                amax = std::max(amax, std::fabs(v));
                sum += v;
            }
            const float d_ref = std::fabs(amax / 127.0f) > 65504.0f ? 65504.0f : (amax / 127.0f);
            const float s_ref = std::fabs(sum) > 65504.0f ? std::copysign(65504.0f, sum) : sum;
            const __half2 ds_got = q_gpu[b].ds;
            CHECK_EQ(__half2float(__low2half(ds_got)), __half2float(__float2half(d_ref)), "Q8_1 d mismatch");
            CHECK_EQ(__half2float(__high2half(ds_got)), __half2float(__float2half(s_ref)), "Q8_1 s mismatch");
            for (int j = 0; j < 32; ++j) {
                int8_t q_ref = 0;
                if (amax != 0.0f) {
                    const float qf = std::round(h_x[b * 32 + j] / d_ref);
                    q_ref = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, qf)));
                }
                CHECK_EQ(static_cast<int>(q_gpu[b].qs[j]), static_cast<int>(q_ref), "Q8_1 qs mismatch");
            }
        }
    }

    // 6c-6e. TC16 kernels require sm_75+; skip explicitly on pre-Turing GPUs while running supported suites.
    if (!has_tc16) {
        std::printf("[SKIP] tc16 kernel subtests require sm_75+ (got sm_%d%d)\n", prop.major, prop.minor);
    } else {
        // 6c. k_tc16_q4k_multi_cpasync (T=8 and T=16) vs CPU FP64 dequantized reference.
        {
            constexpr int K = 256;
            constexpr int n0 = 256, n1 = 128, n2 = 64, n3 = 64;
            auto w0_raw = make_matrix_bytes(12, K, n0, rng, 0.2f);
            auto w1_raw = make_matrix_bytes(12, K, n1, rng, 0.2f);
            auto w2_raw = make_matrix_bytes(12, K, n2, rng, 0.2f);
            auto w3_raw = make_matrix_bytes(12, K, n3, rng, 0.2f);
            auto w0_f = cpu_dequant_q4k_mat(w0_raw, n0, K);
            auto w1_f = cpu_dequant_q4k_mat(w1_raw, n1, K);
            auto w2_f = cpu_dequant_q4k_mat(w2_raw, n2, K);
            auto w3_f = cpu_dequant_q4k_mat(w3_raw, n3, K);

            DeviceBuf<uint8_t> d_w0(w0_raw.size()), d_w1(w1_raw.size()), d_w2(w2_raw.size()), d_w3(w3_raw.size());
            d_w0.upload(w0_raw); d_w1.upload(w1_raw); d_w2.upload(w2_raw); d_w3.upload(w3_raw);

            for (int T : {8, 16}) {
                std::vector<float> h_x(T * K);
                for (float& v : h_x) v = rng.uniform(-1.0f, 1.0f);
                DeviceBuf<float> d_x(T * K);
                DeviceBuf<kern::Q81BlockRaw> d_q8(T * (K / 32));
                DeviceBuf<float> d_y0(T * n0), d_y1(T * n1), d_y2(T * n2), d_y3(T * n3);
                d_x.upload(h_x);
                d_y0.poison_nan(); d_y1.poison_nan(); d_y2.poison_nan(); d_y3.poison_nan();
                kern::k_quantize_q8_1<<<(T * K + 255) / 256, 256>>>(d_x.ptr, d_q8.ptr, T * K);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                const bool ok = tc16::launch_tc16_q4k_multi(
                    d_w0.ptr, d_y0.ptr, n0, d_w1.ptr, d_y1.ptr, n1,
                    d_w2.ptr, d_y2.ptr, n2, d_w3.ptr, d_y3.ptr, n3,
                    d_q8.ptr, K, T, nullptr);
                CHECK_TRUE(ok, "launch_tc16_q4k_multi failed");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto y0 = d_y0.download(), y1 = d_y1.download(), y2 = d_y2.download(), y3 = d_y3.download();
                check_all_finite(y0, "tc16_q4k_multi y0");
                check_all_finite(y1, "tc16_q4k_multi y1");
                check_all_finite(y2, "tc16_q4k_multi y2");
                check_all_finite(y3, "tc16_q4k_multi y3");
                check_matmul_parity(w0_f, h_x, y0, T, n0, K, 0.2, 0.03, "tc16_q4k_multi y0");
                check_matmul_parity(w1_f, h_x, y1, T, n1, K, 0.2, 0.03, "tc16_q4k_multi y1");
                check_matmul_parity(w2_f, h_x, y2, T, n2, K, 0.2, 0.03, "tc16_q4k_multi y2");
                check_matmul_parity(w3_f, h_x, y3, T, n3, K, 0.2, 0.03, "tc16_q4k_multi y3");
            }
        }

        // 6d. k_tc16_q4k_wide_splitk_s1 (BM=16, 32, 64; T=8, 16; K=1024, sk=4) vs CPU FP64 reference.
        {
            constexpr int K = 1024;
            constexpr int N = 128;
            constexpr int sk = 4;
            auto w_raw = make_matrix_bytes(12, K, N, rng, 0.15f);
            auto w_f = cpu_dequant_q4k_mat(w_raw, N, K);
            DeviceBuf<uint8_t> d_w(w_raw.size());
            d_w.upload(w_raw);
            for (int T : {8, 16}) {
                std::vector<float> h_x(T * K);
                for (float& v : h_x) v = rng.uniform(-1.0f, 1.0f);
                DeviceBuf<float> d_x(T * K), d_y(T * N);
                DeviceBuf<kern::Q81BlockRaw> d_q8(T * (K / 32));
                const size_t sc_n = static_cast<size_t>(sk) * T * N;
                DeviceBuf<float> d_sc(sc_n);
                d_x.upload(h_x);
                kern::k_quantize_q8_1<<<(T * K + 255) / 256, 256>>>(d_x.ptr, d_q8.ptr, T * K);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                for (int bm : {16, 32, 64}) {
                    d_y.poison_nan();
                    d_sc.poison_nan();
                    const bool ok = tc16::launch_tc16_q4k_splitk(
                        d_w.ptr, d_q8.ptr, d_y.ptr, d_sc.ptr, sc_n, K, N, T, nullptr, bm, sk);
                    CHECK_TRUE(ok, "launch_tc16_q4k_splitk failed");
                    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                    const auto y_gpu = d_y.download();
                    check_all_finite(y_gpu, "tc16_q4k_wide_splitk");
                    check_matmul_parity(w_f, h_x, y_gpu, T, N, K, 0.35, 0.03, "tc16_q4k_wide_splitk");
                }
            }
        }

        // 6e. Q8_0 exact 4,352-byte bounds test (K=256, N=16 -> 16 * 272 == 4,352 bytes exact allocation).
        {
            constexpr int K = 256;
            constexpr int N = 16;
            constexpr size_t exact_bytes = 4352;
            auto w_raw = make_matrix_bytes(8, K, N, rng, 0.25f);
            CHECK_EQ(w_raw.size(), exact_bytes, "Q8_0 K=256 N=16 must be exactly 4352 bytes");
            auto w_f = cpu_dequant_q8_0_mat(w_raw, N, K);

            // Exact 4,352-byte cudaMalloc so compute-sanitizer memcheck catches any 1-byte over-read.
            DeviceBuf<uint8_t> d_w(exact_bytes);
            d_w.upload(w_raw);
            for (int T : {8, 16}) {
                std::vector<float> h_x(T * K);
                for (float& v : h_x) v = rng.uniform(-1.0f, 1.0f);
                DeviceBuf<float> d_x(T * K), d_y(T * N);
                DeviceBuf<kern::Q81BlockRaw> d_q8(T * (K / 32));
                d_x.upload(h_x);
                kern::k_quantize_q8_1<<<(T * K + 255) / 256, 256>>>(d_x.ptr, d_q8.ptr, T * K);
                GLIMMER_CUDA_CHECK(cudaGetLastError());

                d_y.poison_nan();
                const bool ok = tc16::launch_tc16_ext(8, d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, nullptr);
                CHECK_TRUE(ok, "launch_tc16_ext(Q8_0) failed on 4352-byte buffer");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto y2 = d_y.download();
                check_all_finite(y2, "Q8_0 exact 4352B 2stage");
                check_matmul_parity(w_f, h_x, y2, T, N, K, 0.15, 0.025, "Q8_0 exact 4352B 2stage");

                // Also test splitk_s1/s2 directly on exact 4352-byte buffer (sk=2 exercises empty split path).
                constexpr int sk = 2;
                DeviceBuf<float> d_sc(static_cast<size_t>(sk) * T * N);
                d_y.poison_nan();
                d_sc.poison_nan();
                const dim3 g1(1u, static_cast<unsigned>(sk));
                if (T <= 8) {
                    tc16::ext::k_tc16_q8_0_splitk_s1<1><<<g1, 256>>>(
                        d_w.ptr, reinterpret_cast<const tc16::Q81Block*>(d_q8.ptr), d_sc.ptr, K, N, T, sk);
                } else {
                    tc16::ext::k_tc16_q8_0_splitk_s1<2><<<g1, 256>>>(
                        d_w.ptr, reinterpret_cast<const tc16::Q81Block*>(d_q8.ptr), d_sc.ptr, K, N, T, sk);
                }
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                tc16::ext::k_tc16_q8_0_splitk_s2<0><<<dim3(static_cast<unsigned>(T), 1u), 256>>>(
                    d_sc.ptr, d_y.ptr, N, T, sk);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto ys = d_y.download();
                check_all_finite(ys, "Q8_0 exact 4352B splitk");
                check_matmul_parity(w_f, h_x, ys, T, N, K, 0.15, 0.025, "Q8_0 exact 4352B splitk");
            }
        }
    }

    // 6f. GLIMMER_NO_TC16=1 and ActBufFormat transitions via GlimmerEngine::Impl::project_inner.
    {
        SynthTargetSpec spec;
        spec.n_layers = 2;
        spec.n_embd = 256;
        spec.n_ff = 512;
        spec.n_head = 2;
        spec.n_kv = 2;
        spec.head_dim = 128;
        spec.vocab = 256;
        spec.sw_win = 16;
        spec.mat_type = 12; // Q4_K
        const auto p = tmp.path / "target_q4k_tc16.gguf";
        write_synthetic_target_gguf(p, spec);

        std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
        SampleOptions greedy;
        greedy.temperature = 0.0f;
        RunStats st0{}, st1{};
        unset_env_var("GLIMMER_NO_TC16");
        std::vector<int32_t> out_tc16_on;
        {
            GlimmerEngine eng(p.string(), "", 1, 128, KvMode::Fp16);
            if (has_tc16) {
                CHECK_TRUE(!eng.impl_->disable_tc16, "disable_tc16 must be false when GLIMMER_NO_TC16 unset");
                CHECK_TRUE(eng.impl_->allow_tc16(eng.impl_->ws[0]),
                           "allow_tc16() must be true on sm_75+ when GLIMMER_NO_TC16 unset");
            }
            out_tc16_on = eng.generate(prompt, 4, greedy, false, st0);
        }
        set_env_var("GLIMMER_NO_TC16", "1");
        try {
            GlimmerEngineOptions impl_opts;
            impl_opts.target_gguf = p.string();
            impl_opts.gpus = 1;
            impl_opts.max_context = 128;
            impl_opts.kv_mode = KvMode::Fp16;
            impl_opts.elastic = false;
            impl_opts.kv_init_tokens = 128;
            impl_opts.mmproj_keep_ram = true;
            impl_opts.image_cache_mib = 0;
            GlimmerEngine::Impl impl(impl_opts);
            CHECK_TRUE(impl.disable_tc16, "GLIMMER_NO_TC16=1 must set disable_tc16");
            CHECK_TRUE(!impl.allow_tc16(impl.ws[0]), "GLIMMER_NO_TC16=1 must disable allow_tc16()");

            // ActBufFormat transitions: F16 -> BF16 -> F32 -> Q4_K(T=32, prefill) -> F16 -> Q4_K(T=8, Invalid).
            auto& w = impl.ws[0];
            constexpr int K = 256, N = 64;
            std::vector<float> h_x32(32 * K);
            for (float& v : h_x32) v = rng.uniform(-0.5f, 0.5f);
            DeviceBuf<float> d_x(32 * K), d_y(32 * N);
            d_x.upload(h_x32);

            auto make_gpu_mat = [&](uint32_t gt, const std::vector<uint8_t>& bytes, DeviceBuf<uint8_t>& db) {
                db = DeviceBuf<uint8_t>(bytes.size());
                db.upload(bytes);
                return GpuMatrix{db.ptr, static_cast<int>(gt), K, N, bytes.size(), 0, true, 1.0f};
            };

            const auto b_f16 = make_matrix_bytes(1, K, N, rng, 0.1f);
            const auto b_bf16 = make_matrix_bytes(30, K, N, rng, 0.1f);
            const auto b_f32 = make_matrix_bytes(0, K, N, rng, 0.1f);
            const auto b_q4k = make_matrix_bytes(12, K, N, rng, 0.15f);
            std::vector<float> f_f16(K * N), f_bf16(K * N), f_f32(K * N);
            for (int i = 0; i < K * N; ++i) {
                uint16_t u16 = 0;
                std::memcpy(&u16, b_f16.data() + i * 2, 2);
                f_f16[i] = fp16_bits_to_f32(u16);
                std::memcpy(&u16, b_bf16.data() + i * 2, 2);
                f_bf16[i] = bf16_bits_to_f32(u16);
            }
            std::memcpy(f_f32.data(), b_f32.data(), b_f32.size());
            const auto f_q4k = cpu_dequant_q4k_mat(b_q4k, N, K);

            DeviceBuf<uint8_t> db_f16, db_bf16, db_f32, db_q4k;
            const GpuMatrix m_f16 = make_gpu_mat(1, b_f16, db_f16);
            const GpuMatrix m_bf16 = make_gpu_mat(30, b_bf16, db_bf16);
            const GpuMatrix m_f32 = make_gpu_mat(0, b_f32, db_f32);
            const GpuMatrix m_q4k = make_gpu_mat(12, b_q4k, db_q4k);

            impl.project_inner(w, m_f16, d_x.ptr, d_y.ptr, 8, false);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Fp16, "Expected ActBufFormat::Fp16");
            check_matmul_parity(f_f16, h_x32, d_y.download(), 8, N, K, 1e-2, 5e-3, "ActBufFormat F16");

            impl.project_inner(w, m_bf16, d_x.ptr, d_y.ptr, 8, false);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            if (w.sm_major >= 8) {
                CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Bf16, "Expected ActBufFormat::Bf16 on sm_80+");
            } else {
                CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Fp16 || w.x_f16_fmt == ActBufFormat::Invalid,
                           "Expected ActBufFormat::Fp16 or Invalid for pre-sm_80 BF16 widening");
            }
            check_matmul_parity(f_bf16, h_x32, d_y.download(), 8, N, K, 5e-2, 2e-2, "ActBufFormat BF16");

            impl.project_inner(w, m_f32, d_x.ptr, d_y.ptr, 8, false);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Invalid, "Expected ActBufFormat::Invalid after F32");
            check_matmul_parity(f_f32, h_x32, d_y.download(), 8, N, K, 1e-4, 1e-5, "ActBufFormat F32");

            impl.project_inner(w, m_q4k, d_x.ptr, d_y.ptr, 32, false);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            if (impl.allow_sm61_dp4a(w) && w.x_f16_fmt == ActBufFormat::Invalid) {
                // The Q8_1 DP4A kernel reads w.q8_1, not w.x_f16: the float-buffer label is Invalid and Q8_1 is valid.
                CHECK_TRUE(w.q8_1_valid, "Expected a valid Q8_1 buffer after Q4_K T=32 on the DP4A path");
            } else if (volta70::is_volta_sm70(w.sm_major, w.sm_minor) && volta70::hmma4p8c_ready(w.dev)) {
                CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Invalid || w.x_f16_fmt == ActBufFormat::Fp16,
                           "Volta 4P+8C HMMA reads x_f32 directly or falls back to FP16");
            } else {
                CHECK_TRUE(w.x_f16_fmt == ActBufFormat::MxFp8 || w.x_f16_fmt == ActBufFormat::NvFp4Lt ||
                               w.x_f16_fmt == ActBufFormat::Fp8 || w.x_f16_fmt == ActBufFormat::Bf16 ||
                               w.x_f16_fmt == ActBufFormat::Fp16 || w.x_f16_fmt == ActBufFormat::Fp16Scaled ||
                               w.x_f16_fmt == ActBufFormat::Int8Row,
                           "Expected ActBufFormat::MxFp8, NvFp4Lt, Fp8, Bf16, Fp16, Fp16Scaled, or Int8Row after Q4_K T=32");
            }
            check_matmul_parity(f_q4k, h_x32, d_y.download(), 32, N, K, 0.6, 0.12, "ActBufFormat Q4_K T=32");

            impl.project_inner(w, m_f16, d_x.ptr, d_y.ptr, 8, false);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Fp16, "Expected ActBufFormat::Fp16 transition back");
            check_matmul_parity(f_f16, h_x32, d_y.download(), 8, N, K, 1e-2, 5e-3, "ActBufFormat F16 return");

            impl.project_inner(w, m_q4k, d_x.ptr, d_y.ptr, 8, false);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Invalid, "Expected Invalid after Q4_K T=8 (NO_TC16)");
            CHECK_TRUE(w.q8_1_valid, "Expected q8_1_valid after Q4_K T=8 native fallback");
            check_matmul_parity(f_q4k, h_x32, d_y.download(), 8, N, K, 0.25, 0.04, "NO_TC16 Q4_K T=8");

            GlimmerEngine eng_off(p.string(), "", 1, 128, KvMode::Fp16);
            const auto out_tc16_off = eng_off.generate(prompt, 4, greedy, false, st1);
            CHECK_EQ(out_tc16_off.size(), out_tc16_on.size(), "GLIMMER_NO_TC16=1 output len mismatch");
            CHECK_TRUE(out_tc16_off == out_tc16_on,
                       "GLIMMER_NO_TC16=1 greedy output must match TC16-enabled path");
        } catch (...) {
            if (!unset_env_var_nothrow("GLIMMER_NO_TC16")) {
                std::fprintf(stderr, "[glimmer_unit_tests] warning: failed to restore GLIMMER_NO_TC16\n");
            }
            throw;
        }
        unset_env_var("GLIMMER_NO_TC16");
    }

    std::printf("[PASS] test_kernel_cpu_reference_parity\n");
}

static void test_cvec_projection(const TempDir& tmp) {
    constexpr int H = 512;
    constexpr int T = 4;
    constexpr float post_eps = 1e-8f;
    constexpr float pre_eps = 1e-5f;
    SplitMix64 rng(0xC0FFEEULL);

    std::vector<float> h_res(T * H), h_br(T * H), h_pw(H), h_nw(H), h_dir(H);
    for (float& x : h_res) x = rng.uniform(-1.5f, 1.5f);
    for (float& x : h_br) x = rng.uniform(-1.5f, 1.5f);
    for (float& x : h_pw) x = rng.uniform(0.5f, 1.5f);
    for (float& x : h_nw) x = rng.uniform(0.5f, 1.5f);
    for (float& x : h_dir) x = rng.uniform(-1.0f, 1.0f);
    double dnorm = 0.0;
    for (float x : h_dir) dnorm += static_cast<double>(x) * x;
    dnorm = std::sqrt(dnorm);
    for (float& x : h_dir) x = static_cast<float>(x / dnorm);

    DeviceBuf<float> d_br(T * H), d_pw(H), d_nw(H), d_dir(H);
    d_br.upload(h_br); d_pw.upload(h_pw); d_nw.upload(h_nw); d_dir.upload(h_dir);

    for (int project : {0, 1}) {
        const float s_l = project ? 1.75f : 1.0f;
        std::vector<float> dir = h_dir;
        if (!project) {
            for (float& x : dir) x *= 0.1f;
        }
        d_dir.upload(dir);
        DeviceBuf<float> d_res(T * H), d_out_norm(T * H);
        d_res.upload(h_res);
        d_out_norm.poison_nan();
        kern::launch_residual_cvec_rmsnorm(
            d_res.ptr, d_br.ptr, d_pw.ptr, d_nw.ptr, d_out_norm.ptr, nullptr,
            T, H, post_eps, pre_eps, d_dir.ptr, s_l, project, nullptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto res_gpu = d_res.download();
        const auto out_gpu = d_out_norm.download();
        check_all_finite(res_gpu, "cvec residual");
        check_all_finite(out_gpu, "cvec norm output");
        double max_res_err = 0.0, max_norm_err = 0.0;
        for (int t = 0; t < T; ++t) {
            double bsum = 0.0;
            for (int i = 0; i < H; ++i) bsum += static_cast<double>(h_br[t * H + i]) * h_br[t * H + i];
            const double binv = 1.0 / std::sqrt(bsum / H + post_eps);
            std::vector<double> u(H);
            double dot = 0.0;
            for (int i = 0; i < H; ++i) {
                u[i] = h_res[t * H + i] + h_br[t * H + i] * binv * h_pw[i];
                if (project) dot += u[i] * dir[i];
            }
            double rsum = 0.0;
            for (int i = 0; i < H; ++i) {
                if (project) u[i] -= s_l * dot * dir[i];
                else u[i] += dir[i];
                max_res_err = std::max(max_res_err, std::fabs(res_gpu[t * H + i] - u[i]));
                rsum += u[i] * u[i];
            }
            const double rinv = 1.0 / std::sqrt(rsum / H + pre_eps);
            for (int i = 0; i < H; ++i) {
                const double want = u[i] * rinv * h_nw[i];
                max_norm_err = std::max(max_norm_err, std::fabs(out_gpu[t * H + i] - want));
            }
        }
        CHECK_TRUE(max_res_err < 1e-4f && max_norm_err < 1e-4f,
                   std::string("cvec kernel parity failed for ") + (project ? "project" : "add") +
                       " max_res=" + std::to_string(max_res_err) +
                       " max_norm=" + std::to_string(max_norm_err));
    }

    const auto cvec_path = tmp.path / "cvec.gguf";
    write_synthetic_cvec_gguf(cvec_path, 128, {1, 2, 3}, 0x1234ULL);
    GlimmerEngineOptions o;
    o.control_vectors.push_back({cvec_path.string(), 1.0f});
    o.cvec_mode = 0;
    o.control_vector_first = 2;
    o.control_vector_last = 2;
    const auto tables = load_glimmer_control_vectors(o, 4, 128);
    CHECK_EQ(tables.steered, 1, "range must select only layer 2");
    CHECK_EQ(tables.first, 2, "range first mismatch");
    CHECK_EQ(tables.last, 2, "range last mismatch");
    CHECK_TRUE(tables.s[2] > 0.0f && tables.s[1] == 0.0f && tables.s[3] == 0.0f,
               "only layer 2 must be marked steered");
    double unit = 0.0;
    for (int j = 0; j < 128; ++j) unit += static_cast<double>(tables.dir[2 * 128 + j]) * tables.dir[2 * 128 + j];
    CHECK_TRUE(std::fabs(unit - 1.0) < 1e-5, "stored project direction must be unit length");

    o.control_vector_first = 1;
    o.control_vector_last = 3;
    o.control_vector_single = 1;
    const auto single = load_glimmer_control_vectors(o, 4, 128);
    CHECK_EQ(single.steered, 3, "single:L project direction must apply across the selected range");
    for (int l = 1; l <= 3; ++l) {
        CHECK_TRUE(single.s[l] > 0.0f, "single:L layer missing");
        for (int j = 0; j < 128; ++j) {
            CHECK_TRUE(single.dir[l * 128 + j] == single.dir[1 * 128 + j],
                       "single:L directions must match source layer");
        }
    }

    const auto bad_path = tmp.path / "bad_cvec.gguf";
    write_synthetic_cvec_gguf(bad_path, 128, {1}, 0x5678ULL, "not-controlvector");
    GlimmerEngineOptions bad;
    bad.control_vectors.push_back({bad_path.string(), 1.0f});
    bool threw = false;
    try {
        (void)load_glimmer_control_vectors(bad, 4, 128);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK_TRUE(threw, "non-controlvector architecture must be refused");

    SynthTargetSpec ts;
    ts.n_layers = 2;
    ts.n_embd = 256;
    ts.n_ff = 512;
    ts.n_head = 2;
    ts.n_kv = 2;
    ts.vocab = 256;
    ts.sw_win = 16;
    ts.mat_type = 1;
    const auto target_path = tmp.path / "target_cvec.gguf";
    write_synthetic_target_gguf(target_path, ts);
    write_synthetic_cvec_gguf(cvec_path, 256, {1}, 0x9ABCULL);
    GlimmerEngineOptions eopt;
    eopt.target_gguf = target_path.string();
    eopt.gpus = 1;
    eopt.max_context = 128;
    eopt.kv_mode = KvMode::Fp16;
    eopt.control_vectors.push_back({cvec_path.string(), 1.0f});
    eopt.cvec_mode = 0;
    eopt.control_vector_first = 1;
    eopt.control_vector_last = 1;
    GlimmerEngine eng(eopt);
    CHECK_TRUE(eng.impl_->cvec_active, "engine must load an opt-in control vector");
    CHECK_TRUE(eng.impl_->ws[0].cvec_dir != nullptr, "control-vector table must be uploaded to the workspace");
    SampleOptions greedy;
    greedy.temperature = 0.0f;
    RunStats stats{};
    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    const auto out = eng.generate(prompt, 4, greedy, false, stats);
    CHECK_TRUE(!out.empty(), "steered synthetic generation must produce tokens");
    for (int32_t id : out) CHECK_TRUE(id >= 0 && id < ts.vocab, "steered token out of vocab");

    std::printf("[PASS] test_cvec_projection\n");
}

// ============================================================================
// Helpers for Tests 7-11
// ============================================================================
static std::vector<uint8_t> make_valid_quant_bytes(int qtype, int n_in, int n_out, SplitMix64& rng) {
    int blck = 0, bpb = 0;
    CHECK_TRUE(qtype_block_geometry(qtype, blck, bpb), "Unsupported qtype geometry: " + std::to_string(qtype));
    CHECK_TRUE((n_in % blck) == 0, "n_in not divisible by block size for qtype " + std::to_string(qtype));
    const size_t blocks_per_row = static_cast<size_t>(n_in / blck);
    const size_t row_bytes = blocks_per_row * static_cast<size_t>(bpb);
    std::vector<uint8_t> buf(static_cast<size_t>(n_out) * row_bytes);

    auto wr_u16 = [](uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); };
    const uint16_t d_scales[4] = {
        f32_to_fp16_bits(0.03125f),
        f32_to_fp16_bits(0.0625f),
        f32_to_fp16_bits(0.09375f),
        f32_to_fp16_bits(0.125f),
    };
    const uint16_t d_small[4] = {
        f32_to_fp16_bits(0.0078125f),
        f32_to_fp16_bits(0.015625f),
        f32_to_fp16_bits(0.0234375f),
        f32_to_fp16_bits(0.03125f),
    };

    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    }

    if (qtype == 0) {
        auto* f = reinterpret_cast<float*>(buf.data());
        for (size_t i = 0; i < static_cast<size_t>(n_in) * n_out; ++i) f[i] = rng.uniform(-0.25f, 0.25f);
        return buf;
    }
    if (qtype == 1) {
        auto* h = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < static_cast<size_t>(n_in) * n_out; ++i) h[i] = f32_to_fp16_bits(rng.uniform(-0.25f, 0.25f));
        return buf;
    }
    if (qtype == 30) {
        auto* b = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < static_cast<size_t>(n_in) * n_out; ++i) b[i] = f32_to_bf16_bits(rng.uniform(-0.25f, 0.25f));
        return buf;
    }

    const size_t total_blocks = static_cast<size_t>(n_out) * blocks_per_row;
    for (size_t b = 0; b < total_blocks; ++b) {
        uint8_t* blk = buf.data() + b * static_cast<size_t>(bpb);
        const uint16_t d = d_scales[b & 3u];
        const uint16_t dm = d_small[(b >> 1) & 3u];
        switch (qtype) {
        case 2:  // Q4_0
        case 6:  // Q5_0
        case 8:  // Q8_0
        case 16: // IQ2_XXS
        case 17: // IQ2_XS
        case 18: // IQ3_XXS
        case 19: // IQ1_S
        case 20: // IQ4_NL
        case 21: // IQ3_S
        case 22: // IQ2_S
        case 23: // IQ4_XS
        case 42: // Q2_0
            wr_u16(blk, d);
            break;
        case 3:  // Q4_1
        case 7:  // Q5_1
            wr_u16(blk, d);
            wr_u16(blk + 2, f32_to_fp16_bits(-0.125f + 0.0625f * static_cast<float>(b & 3u)));
            break;
        case 10: // Q2_K
            wr_u16(blk + 80, f32_to_fp16_bits(0.015625f));
            wr_u16(blk + 82, f32_to_fp16_bits(0.0078125f));
            break;
        case 11: // Q3_K
            wr_u16(blk + 108, f32_to_fp16_bits(0.00390625f));
            break;
        case 12: // Q4_K
        case 13: // Q5_K
            wr_u16(blk, f32_to_fp16_bits(0.0078125f));
            wr_u16(blk + 2, dm);
            break;
        case 14: // Q6_K
            wr_u16(blk + 208, f32_to_fp16_bits(0.00390625f));
            break;
        case 29: { // IQ1_M: top nibbles of blk+48/50/52/54 encode fp16 d = 0x2400 (0.015625f)
            const uint16_t d_bits = f32_to_fp16_bits(0.015625f);
            for (int j = 0; j < 4; ++j) {
                uint16_t w = static_cast<uint16_t>(rng.next_u64() & 0x0FFFu);
                w |= static_cast<uint16_t>(((d_bits >> (4 * j)) & 0x0Fu) << 12);
                wr_u16(blk + 48 + j * 2, w);
            }
            break;
        }
        case 39: // MXFP4: E8M0 scale byte
            blk[0] = static_cast<uint8_t>(122u + (b & 3u));
            break;
        case 40: // NVFP4: 4 UE4M3 scales (0x20..0x38 = 0.0625..0.5)
            blk[0] = static_cast<uint8_t>(0x24u + ((b + 0) & 7u));
            blk[1] = static_cast<uint8_t>(0x24u + ((b + 1) & 7u));
            blk[2] = static_cast<uint8_t>(0x24u + ((b + 2) & 7u));
            blk[3] = static_cast<uint8_t>(0x24u + ((b + 3) & 7u));
            break;
        default:
            break;
        }
    }
    return buf;
}

static std::vector<float> cpu_dequant_mat_all(int qtype, const std::vector<uint8_t>& raw, int N, int K) {
    const size_t row_b = qtype_row_bytes(qtype, K);
    CHECK_TRUE(row_b > 0, "cpu_dequant_mat_all invalid row_bytes for qtype " + std::to_string(qtype));
    std::vector<float> out(static_cast<size_t>(N) * K);
    double sum2 = 0.0;
    for (int r = 0; r < N; ++r) {
        const bool ok = strata::glimmer::dequant_row(
            qtype, raw.data() + static_cast<size_t>(r) * row_b, out.data() + static_cast<size_t>(r) * K, K);
        CHECK_TRUE(ok, "dequant_row failed for qtype " + std::to_string(qtype));
    }
    for (float v : out) {
        CHECK_TRUE(std::isfinite(v), "dequant_row produced non-finite value for qtype " + std::to_string(qtype));
        sum2 += static_cast<double>(v) * static_cast<double>(v);
    }
    CHECK_TRUE(sum2 > 1e-10, "Non-tautology failed: zero matrix for qtype " + std::to_string(qtype));
    return out;
}

static std::vector<float> cpu_dequant_q8_1_mat(const std::vector<kern::Q81BlockRaw>& q8, int T, int K) {
    const int nb = K / 32;
    std::vector<float> out(static_cast<size_t>(T) * K);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            const auto& blk = q8[static_cast<size_t>(t) * nb + b];
            const float d = __half2float(__low2half(blk.ds));
            for (int j = 0; j < 32; ++j) {
                out[static_cast<size_t>(t) * K + b * 32 + j] = d * static_cast<float>(blk.qs[j]);
            }
        }
    }
    return out;
}

static void check_matmul_parity_rel(const std::vector<float>& w_f32, const std::vector<float>& x_f32,
                                    const std::vector<float>& y_gpu, int T, int N, int K,
                                    double max_abs_tol, double rel_rms_tol, const std::string& label) {
    double sum_err2 = 0.0, sum_ref2 = 0.0, max_abs = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += static_cast<double>(w_f32[static_cast<size_t>(n) * K + k]) *
                       static_cast<double>(x_f32[static_cast<size_t>(t) * K + k]);
            }
            const double got = static_cast<double>(y_gpu[static_cast<size_t>(t) * N + n]);
            CHECK_TRUE(std::isfinite(got), label + " produced non-finite output");
            const double err = std::fabs(got - ref);
            max_abs = std::max(max_abs, err);
            sum_err2 += err * err;
            sum_ref2 += ref * ref;
        }
    }
    const double rel_rms = (sum_ref2 > 0.0) ? std::sqrt(sum_err2 / sum_ref2) : std::sqrt(sum_err2);
    CHECK_TRUE(max_abs <= max_abs_tol || rel_rms <= rel_rms_tol,
               label + " mismatch max_abs=" + std::to_string(max_abs) +
                   " rel_rms=" + std::to_string(rel_rms));
}

// ============================================================================
// Test 7: All quantized formats with NaN sentinels across T=1,2,4,6,8,15,16,17,256
// ============================================================================
static void test_all24_quants_nan_sentinel(const cudaDeviceProp& prop) {
    (void)prop;
    SplitMix64 rng(0xA1124001ULL);
    constexpr int K = 256;
    constexpr int N = 64;
    const int kAllQuants[] = {
        2, 3, 6, 7, 8,          // Q4_0, Q4_1, Q5_0, Q5_1, Q8_0
        10, 11, 12, 13, 14,     // Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
        16, 17, 18, 19, 20,     // IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL
        21, 22, 23, 29,         // IQ3_S, IQ2_S, IQ4_XS, IQ1_M
        39, 40, 42              // MXFP4, NVFP4, Q2_0
    };
    const int kAllTileTypes[] = {
        0, 1, 30,
        2, 3, 6, 7, 8,
        10, 11, 12, 13, 14,
        16, 17, 18, 19, 20,
        21, 22, 23, 29,
        39, 40, 42
    };
    const int kTokenCounts[] = {1, 2, 4, 6, 8, 15, 16, 17, 256};

    // Pre-build Q8_1 activations for each T
    std::vector<float> h_x_max(256 * K);
    for (float& v : h_x_max) v = rng.uniform(-1.0f, 1.0f);
    DeviceBuf<float> d_x_max(h_x_max.size());
    d_x_max.upload(h_x_max);
    DeviceBuf<kern::Q81BlockRaw> d_q8_max(256 * (K / 32));
    glimmer_quantize_q8_1(d_x_max.ptr, d_q8_max.ptr, K, 256, nullptr);
    GLIMMER_CUDA_CHECK(cudaGetLastError());
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_q8_all = d_q8_max.download();
    const auto h_xq_f32_all = cpu_dequant_q8_1_mat(h_q8_all, 256, K);

    DeviceBuf<float> d_y_max(256 * N);

    // 7a. glimmer_gemv_q8_1 + glimmer_tc16_dispatch across ALL 22 quant types and ALL 9 T values
    for (int qt : kAllQuants) {
        const auto w_raw = make_valid_quant_bytes(qt, K, N, rng);
        const auto w_f32 = cpu_dequant_mat_all(qt, w_raw, N, K);
        DeviceBuf<uint8_t> d_w(w_raw.size());
        d_w.upload(w_raw);
        const std::string qn = qtype_name(qt);

        for (int T : kTokenCounts) {
            // Direct Q8_1 GEMV with NaN sentinel
            d_y_max.poison_nan();
            const bool ok_gemv = glimmer_gemv_q8_1(qt, d_w.ptr, d_q8_max.ptr, d_y_max.ptr, K, N, T, nullptr);
            CHECK_TRUE(ok_gemv, "glimmer_gemv_q8_1 failed for " + qn + " T=" + std::to_string(T));
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto y_full = d_y_max.download();
            std::vector<float> y_gemv(y_full.begin(), y_full.begin() + static_cast<size_t>(T) * N);
            check_all_finite(y_gemv, ("gemv_" + qn).c_str());
            check_matmul_parity_rel(w_f32, h_xq_f32_all, y_gemv, T, N, K, 0.25, 0.05,
                                    "gemv_q8_1 " + qn + " T=" + std::to_string(T));

            // Unified TC16 dispatch with NaN sentinel
            d_y_max.poison_nan();
            const bool ok_tc = glimmer_tc16_dispatch(qt, d_w.ptr, d_q8_max.ptr, d_y_max.ptr, K, N, T, -1, nullptr);
            CHECK_TRUE(ok_tc, "glimmer_tc16_dispatch failed for " + qn + " T=" + std::to_string(T));
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto yt_full = d_y_max.download();
            std::vector<float> y_tc(yt_full.begin(), yt_full.begin() + static_cast<size_t>(T) * N);
            check_all_finite(y_tc, ("tc16_" + qn).c_str());
            check_matmul_parity_rel(w_f32, h_xq_f32_all, y_tc, T, N, K, 0.25, 0.05,
                                    "tc16_dispatch " + qn + " T=" + std::to_string(T));
        }
    }

    // 7b. glimmer_gemv_ffn_swiglu_q8_1 (homogeneous + mixed GSQ-RCO pairs including Q2_0 & NVFP4)
    const std::pair<int, int> kSwigluPairs[] = {
        {42, 42}, {40, 40}, {12, 12}, {10, 10}, {29, 29}, {19, 19}, {8, 8}, {14, 14},
        {42, 40}, {16, 21}, {12, 13}, {29, 10},
    };
    for (const auto& [qg, qu] : kSwigluPairs) {
        const auto wg_raw = make_valid_quant_bytes(qg, K, N, rng);
        const auto wu_raw = make_valid_quant_bytes(qu, K, N, rng);
        const auto wg_f = cpu_dequant_mat_all(qg, wg_raw, N, K);
        const auto wu_f = cpu_dequant_mat_all(qu, wu_raw, N, K);
        DeviceBuf<uint8_t> d_wg(wg_raw.size()), d_wu(wu_raw.size());
        d_wg.upload(wg_raw); d_wu.upload(wu_raw);
        for (int T : {1, 2, 4, 8, 15, 16, 17}) {
            d_y_max.poison_nan();
            const bool ok = glimmer_gemv_ffn_swiglu_q8_1(
                qg, d_wg.ptr, qu, d_wu.ptr, d_q8_max.ptr, d_y_max.ptr, K, N, T, nullptr);
            CHECK_TRUE(ok, "glimmer_gemv_ffn_swiglu_q8_1 failed for " +
                               std::string(qtype_name(qg)) + "/" + qtype_name(qu));
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto yf = d_y_max.download();
            double sum_err2 = 0.0, sum_ref2 = 0.0, max_abs = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int n = 0; n < N; ++n) {
                    double rg = 0.0, ru = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = h_xq_f32_all[static_cast<size_t>(t) * K + k];
                        rg += wg_f[static_cast<size_t>(n) * K + k] * xv;
                        ru += wu_f[static_cast<size_t>(n) * K + k] * xv;
                    }
                    const double ref = (rg / (1.0 + std::exp(-rg))) * ru;
                    const double got = yf[static_cast<size_t>(t) * N + n];
                    CHECK_TRUE(std::isfinite(got), "swiglu produced non-finite value");
                    const double err = std::fabs(got - ref);
                    max_abs = std::max(max_abs, err);
                    sum_err2 += err * err;
                    sum_ref2 += ref * ref;
                }
            }
            const double rel = (sum_ref2 > 0.0) ? std::sqrt(sum_err2 / sum_ref2) : std::sqrt(sum_err2);
            CHECK_TRUE(max_abs <= 0.25 || rel <= 0.05,
                       "swiglu parity failed " + std::string(qtype_name(qg)) + "/" + qtype_name(qu) +
                           " T=" + std::to_string(T) + " max_abs=" + std::to_string(max_abs) +
                           " rel=" + std::to_string(rel));
        }
    }

    // 7c. glimmer_dequant_tile_{bf16,fp16,fp8_e4m3} across ALL 25 types (sub-range row0=7, n_rows=33)
    constexpr int row0 = 7, n_rows = 33;
    DeviceBuf<__nv_bfloat16> d_bf16(n_rows * K);
    DeviceBuf<__half> d_fp16(n_rows * K);
    DeviceBuf<uint8_t> d_fp8(n_rows * K);
    DeviceBuf<float> d_fp8_scale(1);
    for (int qt : kAllTileTypes) {
        const auto w_raw = make_valid_quant_bytes(qt, K, N, rng);
        const auto w_f = cpu_dequant_mat_all(qt, w_raw, N, K);
        DeviceBuf<uint8_t> d_w(w_raw.size());
        d_w.upload(w_raw);
        const std::string qn = qtype_name(qt);

        // BF16 tile
        CHECK_TRUE(glimmer_dequant_tile_bf16(qt, d_w.ptr, d_bf16.ptr, row0, n_rows, K, nullptr),
                   "dequant_tile_bf16 failed for " + qn);
        // FP16 tile
        CHECK_TRUE(glimmer_dequant_tile_fp16(qt, d_w.ptr, d_fp16.ptr, row0, n_rows, K, nullptr),
                   "dequant_tile_fp16 failed for " + qn);
        // FP8 E4M3 tile
        CHECK_TRUE(glimmer_dequant_tile_fp8_e4m3(qt, d_w.ptr, d_fp8.ptr, d_fp8_scale.ptr,
                                                 row0, n_rows, K, 1.0f, nullptr),
                   "dequant_tile_fp8_e4m3 failed for " + qn);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        const auto h_bf16 = d_bf16.download();
        const auto h_fp16 = d_fp16.download();
        const auto h_fp8 = d_fp8.download();
        double max_bf = 0.0, max_fp = 0.0, max_f8 = 0.0;
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < K; ++c) {
                const double ref = w_f[static_cast<size_t>(row0 + r) * K + c];
                const size_t idx = static_cast<size_t>(r) * K + c;
                uint16_t ub = 0;
                std::memcpy(&ub, &h_bf16[idx], 2);
                const double vb = bf16_bits_to_f32(ub);
                const double vf = __half2float(h_fp16[idx]);
                const uint8_t e = h_fp8[idx];
                const int exp8 = (e >> 3) & 0x0Fu;
                const int man8 = e & 0x07u;
                const float sign8 = (e & 0x80u) ? -1.0f : 1.0f;
                double v8 = 0.0;
                if (exp8 == 0) v8 = sign8 * std::ldexp(static_cast<double>(man8), -9);
                else if (exp8 == 15 && man8 == 7) v8 = std::numeric_limits<double>::quiet_NaN();
                else v8 = sign8 * std::ldexp(1.0 + static_cast<double>(man8) * 0.125, exp8 - 7);
                CHECK_TRUE(std::isfinite(vb) && std::isfinite(vf) && std::isfinite(v8),
                           "dequant_tile produced non-finite for " + qn);
                const double denom = std::max(1.0, std::fabs(ref));
                const double ref_f8 = std::max(-448.0, std::min(448.0, ref));
                const double denom_f8 = std::max(1.0, std::fabs(ref_f8));
                max_bf = std::max(max_bf, std::fabs(vb - ref) / denom);
                max_fp = std::max(max_fp, std::fabs(vf - ref) / denom);
                max_f8 = std::max(max_f8, std::fabs(v8 - ref_f8) / denom_f8);
            }
        }
        CHECK_TRUE(max_bf <= 0.008 && max_fp <= 0.002 && max_f8 <= 0.07,
                   "dequant_tile rel error too large for " + qn + " bf=" + std::to_string(max_bf) +
                       " fp=" + std::to_string(max_fp) + " f8=" + std::to_string(max_f8));
    }

    std::printf("[PASS] test_all24_quants_nan_sentinel\n");
}

// ============================================================================
// Test 8: Q4_1 and NVFP4 KV write + Split-KV + FlashAttention + Modulo wrap + 64-way reducer
// ============================================================================
static void cpu_dequant_kv_row_qad(bool is_nvfp4, const uint8_t* cache_row, int n_kv, int head_dim,
                                   std::vector<float>& out) {
    out.resize(static_cast<size_t>(n_kv) * head_dim);
    if (!is_nvfp4) {
        const bool ok = strata::glimmer::dequant_row(3, cache_row, out.data(), n_kv * head_dim);
        CHECK_TRUE(ok, "cpu_dequant_kv_row_qad Q4_1 failed");
    } else {
        // 1x16 NVFP4 KV format: 1 byte E4M3FN scale + 8 bytes E2M1 pairs (9 B/block).
        const int blocks = (n_kv * head_dim) / 16;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = cache_row + static_cast<size_t>(b) * 9;
            const float s = kern::nvfp4_e4m3_to_f32(blk[0]);
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = blk[1 + j];
                out[b * 16 + j * 2 + 0] = kern::nvfp4_e2m1_to_f32(byte & 0x0Fu) * s;
                out[b * 16 + j * 2 + 1] = kern::nvfp4_e2m1_to_f32(byte >> 4) * s;
            }
        }
    }
}

static void test_qad_kv_q4_1_and_nvfp4(const cudaDeviceProp& prop) {
    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int head_dim = 128;
    constexpr int sw_win = 2048;
    constexpr int kv_cap = 2304; // Non-power-of-two compact modulo SWA ring
    constexpr int max_pos_fill = 4099;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int wrap_positions[] = {2047, 2048, 2049, 2303, 2304, 2305, 4095, 4096, 4097};
    SplitMix64 rng(0xBAD41F04ULL);

    std::vector<float> h_qn(head_dim, 1.0f), h_kn(head_dim, 1.0f);
    DeviceBuf<float> d_qn(head_dim), d_kn(head_dim);
    d_qn.upload(h_qn); d_kn.upload(h_kn);
    DeviceBuf<int> d_pos(1);

    // Pre-generate full K, V streams up to pos 4098 so modulo wrap hits exact history
    std::vector<float> h_k_all(static_cast<size_t>(max_pos_fill) * n_kv * head_dim);
    std::vector<float> h_v_all(static_cast<size_t>(max_pos_fill) * n_kv * head_dim);
    for (float& x : h_k_all) x = rng.uniform(-0.8f, 0.8f);
    for (float& x : h_v_all) x = rng.uniform(-0.8f, 0.8f);

    for (bool is_nvfp4 : {false, true}) {
        const int stride = is_nvfp4 ? kern::kv_nvfp4_stride(n_kv, head_dim)
                                    : kern::kv_q4_1_stride(n_kv, head_dim);
        DeviceBuf<uint8_t> d_ck(static_cast<size_t>(kv_cap) * stride);
        DeviceBuf<uint8_t> d_cv(static_cast<size_t>(kv_cap) * stride);
        d_ck.zero(); d_cv.zero();

        constexpr int num_splits = 16;
        constexpr int T = 2;
        DeviceBuf<float> d_q(T * n_head * head_dim);
        DeviceBuf<float> d_out(T * n_head * head_dim);
        DeviceBuf<float> d_po(static_cast<size_t>(T) * n_head * num_splits * head_dim);
        DeviceBuf<float> d_pm(static_cast<size_t>(T) * n_head * num_splits);
        DeviceBuf<float> d_pl(static_cast<size_t>(T) * n_head * num_splits);

        std::vector<float> h_q(T * n_head * head_dim);
        for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);
        d_q.upload(h_q);

        DeviceBuf<float> d_k_chunk(static_cast<size_t>(256) * n_kv * head_dim);
        DeviceBuf<float> d_v_chunk(static_cast<size_t>(256) * n_kv * head_dim);
        int cur_filled = 0;

        auto fill_up_to = [&](int target_end) {
            while (cur_filled < target_end) {
                const int n = std::min(256, target_end - cur_filled);
                const size_t off = static_cast<size_t>(cur_filled) * n_kv * head_dim;
                const size_t cnt = static_cast<size_t>(n) * n_kv * head_dim;
                d_k_chunk.upload(h_k_all.data() + off, cnt);
                d_v_chunk.upload(h_v_all.data() + off, cnt);
                d_pos.upload(&cur_filled, 1);
                if (!is_nvfp4) {
                    kern::k_qk_norm_rope_kv_q4_1<<<dim3(n_kv, n), 64>>>(
                        nullptr, d_k_chunk.ptr, d_v_chunk.ptr, d_qn.ptr, d_kn.ptr,
                        d_ck.ptr, d_cv.ptr, d_pos.ptr, n_head, n_kv, head_dim,
                        1e-5f, 500000.0f, true, kv_cap);
                } else {
                    kern::k_qk_norm_rope_kv_nvfp4<<<dim3(n_kv, n), 64>>>(
                        nullptr, d_k_chunk.ptr, d_v_chunk.ptr, d_qn.ptr, d_kn.ptr,
                        d_ck.ptr, d_cv.ptr, d_pos.ptr, n_head, n_kv, head_dim,
                        1e-5f, 500000.0f, true, kv_cap);
                }
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                cur_filled += n;
            }
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        };

        for (int pos : wrap_positions) {
            fill_up_to(pos + T);
            d_pos.upload(&pos, 1);
            d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_out.poison_nan();
            const dim3 g1(n_kv, (T + 1) / 2, num_splits);
            if (!is_nvfp4) {
                kern::k_gqa_attention_q4_1_split_s1<2, false><<<g1, 256>>>(
                    d_q.ptr, d_ck.ptr, d_cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                    d_pos.ptr, T, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale, num_splits);
            } else {
                kern::k_gqa_attention_nvfp4_split_s1<2, false><<<g1, 256>>>(
                    d_q.ptr, d_ck.ptr, d_cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                    d_pos.ptr, T, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale, num_splits);
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            kern::k_gqa_attention_q8_split_s2<<<dim3(n_head, T), 128>>>(
                d_po.ptr, d_pm.ptr, d_pl.ptr, d_out.ptr, n_head, head_dim, num_splits);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto out_gpu = d_out.download();
            check_all_finite(out_gpu, is_nvfp4 ? "NVFP4 split-KV wrap" : "Q4_1 split-KV wrap");

            // Spot-check row 0, head 0 and head 16 against exact FP32 dequantized cache oracle
            const auto h_ck = d_ck.download();
            const auto h_cv = d_cv.download();
            std::vector<float> kd, vd;
            const int end_p = pos + 1;
            const int start_p = std::max(0, end_p - sw_win);
            for (int h_check : {0, 16}) {
                const int kvh = h_check / 16;
                const float* qv = h_q.data() + static_cast<size_t>(h_check) * head_dim;
                double m = -1e300, l = 0.0;
                std::vector<double> acc(head_dim, 0.0);
                for (int p = start_p; p < end_p; ++p) {
                    const int slot = p % kv_cap;
                    cpu_dequant_kv_row_qad(is_nvfp4, h_ck.data() + static_cast<size_t>(slot) * stride,
                                           n_kv, head_dim, kd);
                    cpu_dequant_kv_row_qad(is_nvfp4, h_cv.data() + static_cast<size_t>(slot) * stride,
                                           n_kv, head_dim, vd);
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(qv[d]) * static_cast<double>(kd[kvh * head_dim + d]);
                    }
                    const double s = dot * static_cast<double>(scale);
                    const double nm = std::max(m, s);
                    const double alpha = (l > 0.0) ? std::exp(m - nm) : 0.0;
                    const double w = std::exp(s - nm);
                    l = l * alpha + w;
                    for (int d = 0; d < head_dim; ++d) {
                        acc[d] = acc[d] * alpha + w * static_cast<double>(vd[kvh * head_dim + d]);
                    }
                    m = nm;
                }
                double max_err = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    const double ref = acc[d] / l;
                    const double got = out_gpu[static_cast<size_t>(h_check) * head_dim + d];
                    max_err = std::max(max_err, std::fabs(got - ref));
                }
                CHECK_TRUE(max_err <= 2e-4,
                           std::string(is_nvfp4 ? "NVFP4" : "Q4_1") + " wrap pos=" +
                               std::to_string(pos) + " h=" + std::to_string(h_check) +
                               " max_err=" + std::to_string(max_err));
            }
        }

        // FlashAttention prefill straddling kv_cap=2304 (pos0=2290, T=33 -> positions 2290..2322)
        constexpr int pf_pos0 = 2290;
        constexpr int pf_T = 33;
        std::vector<float> h_pf_q(static_cast<size_t>(pf_T) * n_head * head_dim);
        for (float& x : h_pf_q) x = rng.uniform(-0.4f, 0.4f);
        DeviceBuf<float> d_pf_q(h_pf_q.size()), d_pf_out(h_pf_q.size());
        d_pf_q.upload(h_pf_q);
        d_pos.upload(&pf_pos0, 1);

        // Non-TC FlashAttention prefill
        d_pf_out.poison_nan();
        if (!is_nvfp4) {
            kern::k_gqa_flash_prefill_qad<false><<<dim3((pf_T + 3) / 4, 2 * n_kv), 256>>>(
                d_pf_q.ptr, d_ck.ptr, d_cv.ptr, d_pf_out.ptr,
                d_pos.ptr, pf_T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
        } else {
            kern::k_gqa_flash_prefill_qad<true><<<dim3((pf_T + 3) / 4, 2 * n_kv), 256>>>(
                d_pf_q.ptr, d_ck.ptr, d_cv.ptr, d_pf_out.ptr,
                d_pos.ptr, pf_T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
        }
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        check_all_finite(d_pf_out.download(), is_nvfp4 ? "NVFP4 flash_prefill" : "Q4_1 flash_prefill");

        if (prop.major >= 8) {
            d_pf_out.poison_nan();
            if (!is_nvfp4) {
                kern::k_gqa_flash_tc_prefill_qad<false><<<dim3((pf_T + 3) / 4, n_kv), 128>>>(
                    d_pf_q.ptr, d_ck.ptr, d_cv.ptr, d_pf_out.ptr,
                    d_pos.ptr, pf_T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
            } else {
                kern::k_gqa_flash_tc_prefill_qad<true><<<dim3((pf_T + 3) / 4, n_kv), 128>>>(
                    d_pf_q.ptr, d_ck.ptr, d_cv.ptr, d_pf_out.ptr,
                    d_pos.ptr, pf_T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            check_all_finite(d_pf_out.download(), is_nvfp4 ? "NVFP4 flash_tc_prefill" : "Q4_1 flash_tc_prefill");
        }
    }

    // 64-way split reducer with external CPU partial merge (<= 1e-5 vs FP64 reference)
    {
        constexpr int T = 2;
        constexpr int n_gpu_sp = 63;
        constexpr int sp_stride = 64;
        const size_t n_rh = static_cast<size_t>(T) * n_head;
        std::vector<float> h_po(n_rh * sp_stride * head_dim, 0.0f);
        std::vector<float> h_pm(n_rh * sp_stride, -std::numeric_limits<float>::infinity());
        std::vector<float> h_pl(n_rh * sp_stride, 0.0f);
        std::vector<float> h_eo(n_rh * head_dim, 0.0f);
        std::vector<float> h_em(n_rh, -std::numeric_limits<float>::infinity());
        std::vector<float> h_el(n_rh, 0.0f);

        for (size_t rh = 0; rh < n_rh; ++rh) {
            for (int s = 0; s < n_gpu_sp; ++s) {
                if ((s % 7) == 0) continue; // leave empty splits
                h_pm[rh * sp_stride + s] = rng.uniform(-5.0f, 5.0f);
                h_pl[rh * sp_stride + s] = rng.uniform(0.1f, 3.0f);
                for (int d = 0; d < head_dim; ++d) {
                    h_po[(rh * sp_stride + s) * head_dim + d] = rng.uniform(-2.0f, 2.0f);
                }
            }
            if ((rh % 5) != 0) { // mix valid & empty external CPU partial
                h_em[rh] = rng.uniform(-4.0f, 6.0f);
                h_el[rh] = rng.uniform(0.5f, 4.0f);
                for (int d = 0; d < head_dim; ++d) {
                    h_eo[rh * head_dim + d] = rng.uniform(-2.0f, 2.0f);
                }
            }
        }
        DeviceBuf<float> d_po(h_po.size()), d_pm(h_pm.size()), d_pl(h_pl.size());
        DeviceBuf<float> d_eo(h_eo.size()), d_em(h_em.size()), d_el(h_el.size());
        DeviceBuf<float> d_out(n_rh * head_dim);
        d_po.upload(h_po); d_pm.upload(h_pm); d_pl.upload(h_pl);
        d_eo.upload(h_eo); d_em.upload(h_em); d_el.upload(h_el);
        d_out.poison_nan();

        kern::launch_gqa_split_reduce(
            d_po.ptr, d_pm.ptr, d_pl.ptr, d_out.ptr,
            T, n_head, head_dim, n_gpu_sp, sp_stride, nullptr,
            d_eo.ptr, d_em.ptr, d_el.ptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_out.download();
        check_all_finite(got, "64-way split reduce ext");

        double max_err = 0.0;
        for (size_t rh = 0; rh < n_rh; ++rh) {
            double mx = -std::numeric_limits<double>::infinity();
            for (int s = 0; s < n_gpu_sp; ++s) {
                const double ms = h_pm[rh * sp_stride + s];
                if (std::isfinite(ms) && h_pl[rh * sp_stride + s] > 0.0f) mx = std::max(mx, ms);
            }
            if (std::isfinite(h_em[rh]) && h_el[rh] > 0.0f) mx = std::max(mx, static_cast<double>(h_em[rh]));
            double denom = 0.0;
            for (int s = 0; s < n_gpu_sp; ++s) {
                const double ms = h_pm[rh * sp_stride + s];
                if (std::isfinite(ms) && h_pl[rh * sp_stride + s] > 0.0f) {
                    denom += static_cast<double>(h_pl[rh * sp_stride + s]) * std::exp(ms - mx);
                }
            }
            const double we = (std::isfinite(h_em[rh]) && h_el[rh] > 0.0f) ? std::exp(h_em[rh] - mx) : 0.0;
            denom += static_cast<double>(h_el[rh]) * we;
            for (int d = 0; d < head_dim; ++d) {
                double v = 0.0;
                for (int s = 0; s < n_gpu_sp; ++s) {
                    const double ms = h_pm[rh * sp_stride + s];
                    if (std::isfinite(ms) && h_pl[rh * sp_stride + s] > 0.0f) {
                        v += static_cast<double>(h_po[(rh * sp_stride + s) * head_dim + d]) * std::exp(ms - mx);
                    }
                }
                v += static_cast<double>(h_eo[rh * head_dim + d]) * we;
                const double ref = (denom > 0.0) ? (v / denom) : 0.0;
                max_err = std::max(max_err, std::fabs(got[rh * head_dim + d] - ref));
            }
        }
        CHECK_TRUE(max_err <= 1e-5, "64-way split reduce ext max_err=" + std::to_string(max_err));
    }

    std::printf("[PASS] test_qad_kv_q4_1_and_nvfp4\n");
}

// ============================================================================
// Test 9: HostDFlashSelector vs GPU k_dflash_selector_chain15 bit-exactness
// ============================================================================
static void test_host_selector_vs_gpu() {
    SplitMix64 rng(0x5E1EC702ULL);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();

    auto compare_cpu_vs_gpu = [&](int vocab, int rank, int32_t anchor,
                                  const std::vector<uint16_t>& pred,
                                  const std::vector<uint16_t>& succ,
                                  const std::vector<kern::DraftCand>& cands,
                                  const std::vector<float>& gate,
                                  const std::vector<uint8_t>& cnts,
                                  const char* label) {
        HostDFlashSelector host_sel;
        host_sel.bind(pred.data(), succ.data(), rank, vocab);
        CHECK_EQ(host_sel.ram_bytes(), 2ULL * static_cast<size_t>(vocab) * rank * 2ULL,
                 "HostDFlashSelector::ram_bytes mismatch");

        std::vector<int32_t> cpu_ids(16, -99);
        std::vector<float> cpu_q(15 * 16, -99.0f);
        host_sel.select_chain15(cands.data(), gate.data(), cpu_ids.data(), cpu_q.data(), anchor, cnts.data());

        DeviceBuf<__nv_bfloat16> d_pred(pred.size()), d_succ(succ.size());
        DeviceBuf<kern::DraftCand> d_cands(cands.size());
        DeviceBuf<float> d_gate(gate.size()), d_q(15 * 16);
        DeviceBuf<int32_t> d_ids(16), d_anchor(1);
        DeviceBuf<uint8_t> d_cnt(cnts.size());

        d_pred.upload(reinterpret_cast<const __nv_bfloat16*>(pred.data()), pred.size());
        d_succ.upload(reinterpret_cast<const __nv_bfloat16*>(succ.data()), succ.size());
        d_cands.upload(cands);
        d_gate.upload(gate);
        d_cnt.upload(cnts);
        d_anchor.upload(&anchor, 1);
        d_q.poison_nan();

        kern::k_dflash_selector_chain15<<<1, 512>>>(
            d_pred.ptr, d_succ.ptr, d_cands.ptr, d_gate.ptr,
            d_ids.ptr, d_q.ptr, d_anchor.ptr, rank, vocab, d_cnt.ptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        const auto gpu_ids = d_ids.download();
        const auto gpu_q = d_q.download();
        for (int i = 0; i < 16; ++i) {
            CHECK_EQ(cpu_ids[i], gpu_ids[i],
                     std::string(label) + " id mismatch at step " + std::to_string(i));
        }
        CHECK_EQ(count_diffs_bits(cpu_q.data(), gpu_q.data(), 15 * 16), 0,
                 std::string(label) + " out_cand_q bit-exact mismatch");
    };

    // 9a. Random rank=256 full 15-step chain
    {
        constexpr int V = 128, R = 256;
        std::vector<uint16_t> pred(V * R), succ(V * R);
        for (auto& x : pred) x = f32_to_bf16_bits(rng.uniform(-0.5f, 0.5f));
        for (auto& x : succ) x = f32_to_bf16_bits(rng.uniform(-0.5f, 0.5f));
        std::vector<float> gate(15 * R);
        for (auto& x : gate) x = rng.uniform(-1.0f, 1.0f);
        std::vector<kern::DraftCand> cands(15 * 16);
        std::vector<uint8_t> cnts(15, 16);
        for (int r = 0; r < 15; ++r) {
            for (int c = 0; c < 16; ++c) {
                cands[r * 16 + c] = {rng.uniform(-2.0f, 2.0f), static_cast<int32_t>((r * 7 + c * 5) % V)};
            }
        }
        compare_cpu_vs_gpu(V, R, 11, pred, succ, cands, gate, cnts, "random_rank256_chain15");
    }

    // 9b. Unaligned rank=65 + exact ties + NaNs + empty candidate rows
    {
        constexpr int V = 64, R = 65;
        std::vector<uint16_t> pred(V * R, 0), succ(V * R, 0);
        std::vector<float> gate(15 * R, 0.0f);
        std::vector<kern::DraftCand> cands(15 * 16, {ninf, 0});
        std::vector<uint8_t> cnts(15, 4);
        // Row 0: empty
        cnts[0] = 0;
        // Row 1: exact score tie between ID 17 and ID 3 (ID 3 must win!)
        cands[1 * 16 + 0] = {2.5f, 17};
        cands[1 * 16 + 1] = {2.5f, 3};
        cands[1 * 16 + 2] = {qnan, 9};
        cands[1 * 16 + 3] = {2.5f, 25};
        // Row 5: empty
        cnts[5] = 0;
        // Row 14: all NaN scores
        cnts[14] = 2;
        cands[14 * 16 + 0] = {qnan, 5};
        cands[14 * 16 + 1] = {qnan, 8};
        // Other rows: normal finite candidates with rerank
        const uint16_t bf1 = f32_to_bf16_bits(1.0f);
        for (int r = 0; r < 15; ++r) {
            if (r == 0 || r == 1 || r == 5 || r == 14) continue;
            cnts[r] = 3;
            cands[r * 16 + 0] = {1.0f, (r + 1) % V};
            cands[r * 16 + 1] = {0.9f, (r + 5) % V};
            cands[r * 16 + 2] = {0.8f, (r + 9) % V};
            pred[((r) % V) * R + 64] = bf1;
            succ[((r + 5) % V) * R + 64] = f32_to_bf16_bits(3.0f);
            gate[r * R + 64] = 1.0f;
        }
        compare_cpu_vs_gpu(V, R, 2, pred, succ, cands, gate, cnts, "edges_rank65_ties_nan_empty");
    }

    std::printf("[PASS] test_host_selector_vs_gpu\n");
}

// ============================================================================
// Test 10: SuffixDrafter decoupled const peek(W) vs commit & cursor reset
// ============================================================================
static void test_suffix_peek_commit() {
    SuffixDrafter sd;
    // Build a prompt containing a repeated 4-gram pattern with 20 tokens of continuation
    std::vector<int32_t> prompt = {
        10, 20, 30, 40,
        101, 102, 103, 104, 105, 106, 107, 108,
        109, 110, 111, 112, 113, 114, 115, 116,
        117, 118, 119, 120,
        1, 2, 3, 4,
        10, 20, 30, 40
    };
    sd.reset(prompt);
    const size_t hist0 = sd.history_size();
    const int cur0 = sd.cursor_pos();
    const bool locked0 = sd.cursor_locked();
    CHECK_EQ(hist0, prompt.size(), "SuffixDrafter initial history size mismatch");
    CHECK_TRUE(!locked0, "SuffixDrafter must start unlocked");

    // Repeated const peek across W = 1, 2, 4, 8, 16 must NEVER mutate state
    const SuffixDrafter& csd = sd;
    for (int W : {1, 2, 4, 8, 16}) {
        const SuffixProposal p1 = csd.peek(W);
        const SuffixProposal p2 = csd.peek(W);
        CHECK_EQ(sd.history_size(), hist0, "peek() mutated history_size");
        CHECK_EQ(sd.cursor_pos(), cur0, "peek() mutated cursor_pos");
        CHECK_EQ(sd.cursor_locked(), locked0, "peek() mutated cursor_locked");
        CHECK_EQ(p1.width, W, "peek(W) adaptive width mismatch");
        CHECK_EQ(static_cast<int>(p1.ids.size()), W, "peek(W) ids size mismatch");
        CHECK_TRUE(p1.ids == p2.ids, "Repeated peek(W) must be deterministic");
        if (W >= 2) {
            CHECK_TRUE(p1.has_draft(), "peek(W>=2) should have draft");
            CHECK_EQ(p1.ids[0], 40, "peek anchor token mismatch");
            for (int i = 1; i < W; ++i) {
                CHECK_EQ(p1.ids[i], 100 + i, "peek continuation token mismatch");
            }
        }
    }

    // Wrong anchor must return empty proposal
    CHECK_TRUE(!csd.peek(999, 8).has_draft(), "peek with mismatched anchor must return empty");

    // Partial accept + commit locks cursor for O(1) follow-up
    const SuffixProposal p8 = csd.peek(8);
    CHECK_TRUE(p8.tentative_cursor >= 0, "Expected valid tentative_cursor");
    const int32_t acc4[4] = {101, 102, 103, 104};
    sd.commit(4, acc4, p8.tentative_cursor + 4);
    CHECK_TRUE(sd.cursor_locked(), "commit() with valid next_cursor must lock cursor");
    const SuffixProposal p_next = csd.peek(8);
    CHECK_TRUE(p_next.from_cursor, "Locked follow-up peek must come from cursor");
    CHECK_EQ(p_next.ids[0], 104, "Locked cursor anchor mismatch");
    CHECK_EQ(p_next.ids[1], 105, "Locked cursor continuation mismatch");

    // Rejection unlocks cursor cleanly
    const int32_t rej[1] = {777};
    sd.commit(1, rej, -1);
    CHECK_TRUE(!sd.cursor_locked(), "commit() with next_cursor=-1 must unlock cursor");
    CHECK_EQ(sd.cursor_pos(), -1, "Rejected commit must clear cursor_pos");

    // Re-lock and verify reset_cursor() preserves history while clearing lock
    const size_t sz_before = sd.history_size();
    sd.reset_cursor();
    CHECK_EQ(sd.history_size(), sz_before, "reset_cursor() must preserve history");
    CHECK_TRUE(!sd.cursor_locked(), "reset_cursor() must clear lock");

    // Non-matching tail returns no draft
    const int32_t miss[4] = {900, 901, 902, 903};
    sd.commit(4, miss, -1);
    CHECK_TRUE(!csd.peek(16).has_draft(), "Non-matching 4-gram must return no draft");

    std::printf("[PASS] test_suffix_peek_commit\n");
}

static void test_suffix_shadow_codec_inkling2() {
    std::vector<std::string> toks(256);
    std::vector<int32_t> types(256, 1);
    int ex = 0;
    for (int b = 0; b < 256; ++b) {
        const bool kept = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
        const uint32_t cp = kept ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + ex++);
        if (cp < 0x80u) toks[static_cast<size_t>(b)] = std::string(1, static_cast<char>(cp));
        else toks[static_cast<size_t>(b)] = {static_cast<char>(0xC0u | (cp >> 6)), static_cast<char>(0x80u | (cp & 0x3Fu))};
    }
    const int32_t id_ctrl = static_cast<int32_t>(toks.size());
    toks.push_back("<|endoftext|>"); types.push_back(3);
    const int32_t id_html = static_cast<int32_t>(toks.size());
    toks.push_back("HTMLParser"); types.push_back(1);
    const int32_t id_123 = static_cast<int32_t>(toks.size());
    toks.push_back("123"); types.push_back(1);
    const int32_t id_456 = static_cast<int32_t>(toks.size());
    toks.push_back("456"); types.push_back(1);

    GlimmerBpeCodec codec;
    std::string err;
    CHECK_TRUE(codec.load_from_memory(toks, {}, "inkling2", /*ignore_merges=*/true, &types, &err),
               "GlimmerBpeCodec::load_from_memory(inkling2) failed");
    {
        std::vector<int32_t> ids;
        CHECK_TRUE(codec.encode("HTMLParser", 10, ids) && ids.size() == 1 && ids[0] == id_html,
                   "inkling2 HTMLParser stays single piece");
        CHECK_TRUE(codec.encode("1234567", 7, ids) && ids.size() == 3 && ids[0] == id_123 && ids[1] == id_456 && ids[2] == '7',
                   "inkling2 digits split 123|456|7");
        CHECK_TRUE(codec.encode("<|endoftext|>", 13, ids) && ids.size() > 1 && ids[0] != id_ctrl,
                   "token_type != 1 excluded from normal encode()");
    }
    ShadowCodec sc;
    sc.ctx = &codec;
    sc.piece = [](void* c, int32_t id, const char** d, size_t* l) { return static_cast<const GlimmerBpeCodec*>(c)->piece(id, d, l); };
    sc.decode = [](void* c, const int32_t* ids, size_t n, std::string& o) { return static_cast<const GlimmerBpeCodec*>(c)->decode(ids, n, o); };
    sc.encode = [](void* c, const char* d, size_t l, std::vector<int32_t>& o) { return static_cast<const GlimmerBpeCodec*>(c)->encode(d, l, o); };

    const std::string body = "def compute_total(items):\n    total = 0\n    for item in items:\n        total += item\n    return total\n";
    auto enc = [&](const std::string& s) { std::vector<int32_t> o; CHECK_TRUE(codec.encode(s.data(), s.size(), o), "encode failed"); return o; };
    auto check_shadow = [&](const std::string& prompt_txt, const std::string& reply_txt, int expected_src, const char* label) {
        SuffixDrafter sd;
        sd.set_shadow_codec(sc);
        const auto p = enc(prompt_txt), r = enc(reply_txt);
        sd.reset(p);
        bool hit = false, locked_hit = false;
        for (size_t i = 0; i < r.size(); ++i) {
            const SuffixPeekResult pr = sd.peek_with_shadow(r[i], 16);
            if (pr.has_draft() && pr.source == expected_src) {
                hit = true;
                if (i + 1 < r.size() && pr.draft_tokens[0] == r[i + 1]) {
                    sd.commit(1, &r[i + 1], pr.tentative_cursor + 1, pr.source);
                    const SuffixPeekResult p2 = sd.peek_with_shadow(r[i + 1], 16);
                    locked_hit = p2.has_draft() && p2.from_cursor && p2.source == expected_src;
                    break;
                }
            }
            if (i + 1 < r.size()) sd.commit(1, &r[i + 1], -1);
        }
        CHECK_TRUE(hit, label);
        CHECK_TRUE(locked_hit, "shadow locked cursor follow-up failed");
    };
    check_shadow(body, "{\"content\":\"def compute_total(items):\\n    total = 0\\n    for item in items:\\n",
                 SuffixDrafter::kSourceJsonShadow, "JSON shadow view did not fire");
    check_shadow(body, "```diff\n--- a/x.py\n+++ b/x.py\n@@ -1,5 +1,5 @@\n+def compute_total(items):\n+    total = 0\n+    for item in items:\n",
                 SuffixDrafter::kSourceDiffShadow, "Diff shadow view did not fire");
    check_shadow("  1: def compute_total(items):\n  2:     total = 0\n  3:     for item in items:\n  4:         total += item\n  5:     return total\n",
                 "def compute_total(items):\n    total = 0\n    for item in items:\n",
                 SuffixDrafter::kSourceLineShadow, "Line-number shadow view did not fire");
    std::printf("[PASS] test_suffix_shadow_codec_inkling2\n");
}

// ============================================================================
// Test 11: cpu_ffn_slice_worker Base vs AVX2/AVX512 parity + SharedKvPageCore
// ============================================================================
static void test_cpu_ffn_and_shared_kv_pool(const TempDir& tmp) {
    SplitMix64 rng(0xCFF90001ULL);

    // Part A: cpu_ffn_slice_worker across mixed gate/up/down quant types (incl. Q2_0 & NVFP4)
    {
        struct Triplet { int g, u, d; };
        const Triplet kTriplets[] = {
            {42, 40, 12}, // Q2_0 / NVFP4 / Q4_K
            {40, 42, 8},  // NVFP4 / Q2_0 / Q8_0
            {10, 29, 23}, // Q2_K / IQ1_M / IQ4_XS
            {19, 16, 21}, // IQ1_S / IQ2_XXS / IQ3_S
            {2,  3,  7},  // Q4_0 / Q4_1 / Q5_1
            {11, 13, 14}, // Q3_K / Q5_K / Q6_K
            {1,  30, 39}, // F16 / BF16 / MXFP4
        };
        const CpuSimdLevel detected = cpu_ffn_detect_simd();
        std::vector<CpuSimdLevel> levels = {CpuSimdLevel::Base};
        if (static_cast<int>(detected) >= static_cast<int>(CpuSimdLevel::Avx2)) {
            levels.push_back(CpuSimdLevel::Avx2);
        }
        if (static_cast<int>(detected) >= static_cast<int>(CpuSimdLevel::Avx512Vnni)) {
            levels.push_back(CpuSimdLevel::Avx512Vnni);
        }

        constexpr int H = 256;
        constexpr int C = 1;
        constexpr int GD = 256;
        constexpr int FF = C * GD;
        constexpr int T = 5;

        std::vector<float> h_x(T * H);
        for (float& v : h_x) v = rng.uniform(-0.8f, 0.8f);

        for (const auto& tr : kTriplets) {
            const auto wg = make_valid_quant_bytes(tr.g, H, FF, rng);
            const auto wu = make_valid_quant_bytes(tr.u, H, FF, rng);
            const auto wd = make_valid_quant_bytes(tr.d, FF, H, rng);

            std::vector<float> act_base(T * FF), y_base(T * H);
            CpuFfnSliceParams p{};
            p.x_f32 = h_x.data();
            p.T = T;
            p.n_embd = H;
            p.c_groups = C;
            p.group_dim = GD;
            p.gate = {wg.data(), tr.g, H, FF, cpu_ffn_row_bytes(tr.g, H)};
            p.up   = {wu.data(), tr.u, H, FF, cpu_ffn_row_bytes(tr.u, H)};
            p.down = {wd.data(), tr.d, FF, H, cpu_ffn_row_bytes(tr.d, FF)};
            p.act_mid = act_base.data();
            p.y_cpu = y_base.data();
            p.simd_override = CpuSimdLevel::Base;
            cpu_ffn_slice_worker(p, 0, 1);
            check_all_finite(y_base, "cpu_ffn Base output");

            // Dense FP64 oracle check (sanity vs dequantized weights)
            const auto wg_f = cpu_dequant_mat_all(tr.g, wg, FF, H);
            const auto wu_f = cpu_dequant_mat_all(tr.u, wu, FF, H);
            const auto wd_f = cpu_dequant_mat_all(tr.d, wd, H, FF);
            std::vector<double> act_oracle(T * FF, 0.0);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < FF; ++j) {
                    double rg = 0.0, ru = 0.0;
                    for (int k = 0; k < H; ++k) {
                        const double xv = h_x[t * H + k];
                        rg += wg_f[j * H + k] * xv;
                        ru += wu_f[j * H + k] * xv;
                    }
                    act_oracle[t * FF + j] = (rg / (1.0 + std::exp(-rg))) * ru;
                }
            }
            double se = 0.0, sr = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int n = 0; n < H; ++n) {
                    double ref = 0.0;
                    for (int j = 0; j < FF; ++j) ref += wd_f[n * FF + j] * act_oracle[t * FF + j];
                    const double err = y_base[t * H + n] - ref;
                    se += err * err;
                    sr += ref * ref;
                }
            }
            const double oracle_rel = (sr > 0.0) ? std::sqrt(se / sr) : std::sqrt(se);
            CHECK_TRUE(oracle_rel <= 0.12,
                       "cpu_ffn Base vs dense FP64 oracle rel=" + std::to_string(oracle_rel));

            // Base vs AVX2 / AVX512 parity
            for (CpuSimdLevel lv : levels) {
                if (lv == CpuSimdLevel::Base) continue;
                std::vector<float> act_v(T * FF), y_v(T * H);
                CpuFfnSliceParams pv = p;
                pv.act_mid = act_v.data();
                pv.y_cpu = y_v.data();
                pv.simd_override = lv;
                cpu_ffn_slice_worker(pv, 0, 1);
                check_all_finite(y_v, "cpu_ffn SIMD output");
                double max_abs = 0.0, sum_e2 = 0.0, sum_r2 = 0.0;
                for (size_t i = 0; i < y_base.size(); ++i) {
                    const double e = std::fabs(y_v[i] - y_base[i]);
                    max_abs = std::max(max_abs, e);
                    sum_e2 += e * e;
                    sum_r2 += static_cast<double>(y_base[i]) * y_base[i];
                }
                const double rms = std::sqrt(sum_r2 / std::max<size_t>(1, y_base.size()));
                const double rel = (sum_r2 > 0.0) ? std::sqrt(sum_e2 / sum_r2) : std::sqrt(sum_e2);
                CHECK_TRUE(rel <= 1e-4 && max_abs <= std::max(1e-2, 1e-4 * rms),
                           std::string("cpu_ffn ") + cpu_ffn_simd_name(lv) +
                               " vs Base mismatch max_abs=" + std::to_string(max_abs) +
                               " rel=" + std::to_string(rel));
            }
        }

        // Verify accumulate_y=true adds into pre-existing y_cpu (FP32 pre-norm join contract)
        {
            const auto wg = make_valid_quant_bytes(42, H, FF, rng);
            const auto wu = make_valid_quant_bytes(40, H, FF, rng);
            const auto wd = make_valid_quant_bytes(12, FF, H, rng);
            std::vector<float> act(T * FF), y_fresh(T * H), y_acc(T * H, 1.5f);
            CpuFfnSliceParams p{};
            p.x_f32 = h_x.data(); p.T = T; p.n_embd = H; p.c_groups = C; p.group_dim = GD;
            p.gate = {wg.data(), 42, H, FF, cpu_ffn_row_bytes(42, H)};
            p.up   = {wu.data(), 40, H, FF, cpu_ffn_row_bytes(40, H)};
            p.down = {wd.data(), 12, FF, H, cpu_ffn_row_bytes(12, FF)};
            p.act_mid = act.data(); p.y_cpu = y_fresh.data();
            cpu_ffn_slice_worker(p, 0, 1);
            p.y_cpu = y_acc.data(); p.accumulate_y = true;
            cpu_ffn_slice_worker(p, 0, 1);
            for (size_t i = 0; i < y_fresh.size(); ++i) {
                CHECK_TRUE(std::fabs(y_acc[i] - (1.5f + y_fresh[i])) < 1e-4f,
                           "accumulate_y=true did not preserve FP32 pre-norm join sum");
            }
        }

        // Regression (v0.2.49 P0): non-unity NVFP4 per-tensor scales on hybrid HostFfnLayer
        // must apply gate_scale/up_scale in Phase 1 and down_scale in Phase 2 (both fresh & accumulate_y).
        {
            const auto wg = make_valid_quant_bytes(40, H, FF, rng);
            const auto wu = make_valid_quant_bytes(40, H, FF, rng);
            const auto wd = make_valid_quant_bytes(40, FF, H, rng);
            constexpr float kGateScale = 0.00075f;
            constexpr float kUpScale   = 0.00125f;
            constexpr float kDownScale = 0.00042f;
            const auto wg_f = cpu_dequant_mat_all(40, wg, FF, H);
            const auto wu_f = cpu_dequant_mat_all(40, wu, FF, H);
            const auto wd_f = cpu_dequant_mat_all(40, wd, H, FF);
            std::vector<double> act_oracle(T * FF, 0.0);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < FF; ++j) {
                    double rg = 0.0, ru = 0.0;
                    for (int k = 0; k < H; ++k) {
                        const double xv = h_x[t * H + k];
                        rg += wg_f[j * H + k] * xv;
                        ru += wu_f[j * H + k] * xv;
                    }
                    rg *= static_cast<double>(kGateScale);
                    ru *= static_cast<double>(kUpScale);
                    act_oracle[t * FF + j] = (rg / (1.0 + std::exp(-rg))) * ru;
                }
            }
            std::vector<double> y_oracle(T * H, 0.0);
            for (int t = 0; t < T; ++t) {
                for (int n = 0; n < H; ++n) {
                    double ref = 0.0;
                    for (int j = 0; j < FF; ++j) ref += wd_f[n * FF + j] * act_oracle[t * FF + j];
                    y_oracle[t * H + n] = ref * static_cast<double>(kDownScale);
                }
            }

            std::vector<float> act_s(T * FF), y_s(T * H), y_acc_s(T * H, 0.25f);
            CpuFfnSliceParams ps{};
            ps.x_f32 = h_x.data(); ps.T = T; ps.n_embd = H; ps.c_groups = C; ps.group_dim = GD;
            ps.gate = {wg.data(), 40, H, FF, cpu_ffn_row_bytes(40, H), kGateScale};
            ps.up   = {wu.data(), 40, H, FF, cpu_ffn_row_bytes(40, H), kUpScale};
            ps.down = {wd.data(), 40, FF, H, cpu_ffn_row_bytes(40, FF), kDownScale};
            ps.act_mid = act_s.data();
            ps.y_cpu = y_s.data();
            ps.simd_override = CpuSimdLevel::Base;
            cpu_ffn_slice_worker(ps, 0, 1);
            check_all_finite(y_s, "cpu_ffn NVFP4 scaled Base output");

            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < y_s.size(); ++i) {
                const double err = y_s[i] - y_oracle[i];
                se += err * err;
                sr += y_oracle[i] * y_oracle[i];
            }
            const double oracle_rel = (sr > 0.0) ? std::sqrt(se / sr) : std::sqrt(se);
            CHECK_TRUE(oracle_rel <= 0.12,
                       "cpu_ffn NVFP4 non-unity scale vs dense FP64 oracle rel=" + std::to_string(oracle_rel));

            // accumulate_y=true must scale down partial by kDownScale before adding
            CpuFfnSliceParams pa = ps;
            pa.y_cpu = y_acc_s.data();
            pa.accumulate_y = true;
            cpu_ffn_slice_worker(pa, 0, 1);
            for (size_t i = 0; i < y_s.size(); ++i) {
                CHECK_TRUE(std::fabs(y_acc_s[i] - (0.25f + y_s[i])) < 1e-6f,
                           "cpu_ffn NVFP4 non-unity scale accumulate_y mismatch");
            }

            // Base vs AVX2/AVX512 parity under non-unity NVFP4 scales
            for (CpuSimdLevel lv : levels) {
                if (lv == CpuSimdLevel::Base) continue;
                std::vector<float> act_v(T * FF), y_v(T * H);
                CpuFfnSliceParams pv = ps;
                pv.act_mid = act_v.data();
                pv.y_cpu = y_v.data();
                pv.simd_override = lv;
                cpu_ffn_slice_worker(pv, 0, 1);
                double sum_e2 = 0.0, sum_r2 = 0.0;
                for (size_t i = 0; i < y_s.size(); ++i) {
                    const double e = std::fabs(y_v[i] - y_s[i]);
                    sum_e2 += e * e;
                    sum_r2 += static_cast<double>(y_s[i]) * y_s[i];
                }
                const double rel = (sum_r2 > 0.0) ? std::sqrt(sum_e2 / sum_r2) : std::sqrt(sum_e2);
                CHECK_TRUE(rel <= 1e-4,
                           std::string("cpu_ffn NVFP4 scaled ") + cpu_ffn_simd_name(lv) + " vs Base rel=" + std::to_string(rel));
            }
        }
    }

    // Part B: SharedKvPageCore CoW / eviction / deferred-release / OOM recovery invariants
    {
        SharedKvPageCore pool;
        pool.init(16, 8, 8, 64);
        CHECK_EQ(pool.free_pages(), 16, "Initial free_pages must be 16");

        // Atomic OOM: request 10 pages when 8 left must leave state completely untouched
        auto r0 = pool.prepare_write(0, 0, 8 * 64);
        CHECK_TRUE(r0.ok && pool.free_pages() == 8, "Slot 0 write of 8 pages failed");
        auto r_oom = pool.prepare_write(1, 0, 10 * 64); // exceeds max_pages_per_slot
        CHECK_TRUE(!r_oom.ok, "Oversized prepare_write must fail");
        pool.init(12, 8, 12, 64);
        auto r_a = pool.prepare_write(0, 0, 6 * 64);
        CHECK_TRUE(r_a.ok && pool.free_pages() == 6, "Initial 6-page alloc failed");
        auto r_b = pool.prepare_write(1, 0, 7 * 64);
        CHECK_TRUE(!r_b.ok, "OOM prepare_write must fail atomically");
        CHECK_EQ(pool.free_pages(), 6, "OOM must not leak free pages");
        CHECK_EQ(pool.active_pages[1], 0, "OOM must not mutate slot 1 active_pages");

        // O(1) zero-copy prefix share + lazy CoW on partial-page write
        int64_t shared_n = 0;
        std::string err;
        CHECK_TRUE(pool.share_prefix(0, 1, 4 * 64, shared_n, err), "share_prefix failed");
        CHECK_EQ(shared_n, 4, "share_prefix count mismatch");
        CHECK_EQ(pool.free_pages(), 6, "share_prefix must be zero-copy (no new allocs)");
        const int32_t orig_p3 = pool.slot_pt(1)[3];
        auto r_cow = pool.prepare_write(1, 3 * 64 + 10, 16);
        CHECK_TRUE(r_cow.ok, "CoW partial-page write failed");
        CHECK_EQ(r_cow.cow_copies.size(), 1u, "CoW partial write must emit 1 copy descriptor");
        CHECK_EQ(r_cow.cow_copies[0].src, orig_p3, "CoW src page mismatch");
        CHECK_TRUE(pool.slot_pt(1)[3] != orig_p3, "CoW must assign new phys page");
        CHECK_EQ(pool.refcount[static_cast<size_t>(orig_p3)], 1u, "CoW must drop old shared refcount to 1");

        // Deferred release: pages stay unavailable until fence retires
        pool.release_from(1, 0, /*defer_fence=*/10);
        CHECK_TRUE(pool.pending_release_pages > 0, "Deferred release must populate pending_releases");
        const int64_t free_before = pool.free_pages();
        CHECK_EQ(pool.complete_release(9), 0, "complete_release(9) must not retire fence 10");
        CHECK_EQ(pool.free_pages(), free_before, "Premature recycle detected before fence 10");
        const int64_t freed = pool.complete_release(10);
        CHECK_TRUE(freed > 0 && pool.pending_release_pages == 0, "complete_release(10) must retire all pending pages");

        // Radix prefix cache image-digest isolation
        std::vector<int32_t> toks(128);
        for (int i = 0; i < 128; ++i) toks[i] = i + 1;
        const uint64_t imgA[2] = {0x1111ULL, 0ULL};
        const uint64_t imgB[2] = {0x2222ULL, 0ULL};
        CHECK_EQ(pool.publish_radix_prefix(0, toks.data(), 128, imgA), 2, "publish_radix_prefix failed");
        CHECK_EQ(pool.match_and_bind_radix_prefix(2, toks.data(), 128, imgB), 0,
                 "Different image digest must NEVER alias cached prefix");
        CHECK_EQ(pool.match_and_bind_radix_prefix(2, toks.data(), 128, imgA), 2,
                 "Matching image digest must hit cached prefix");

        // Eviction only drops unreferenced (refcount == 1) cache entries
        pool.release_from(0, 0);
        pool.release_from(2, 0);
        const int64_t free_pre_evict = pool.free_pages();
        const int64_t evicted = pool.evict_idle_cached(12);
        CHECK_TRUE(evicted == 2 && pool.free_pages() == free_pre_evict + 2,
                   "evict_idle_cached must reclaim 2 unreferenced cached pages");

        // Idle eviction ordering & active victim selection
        const std::vector<KvSlotCandidate> cands = {
            {0, false, true,  false, 10, 4, 0, 4}, // cached LRU
            {1, false, false, false, 50, 2, 0, 2}, // uncached
            {2, false, true,  false, 30, 4, 0, 4}, // cached prefer_slot
            {3, false, true,  true,   1, 8, 0, 8}, // protected
        };
        const auto idle_ord = SharedKvPageCore::pick_idle_evict_order(cands, 2);
        CHECK_EQ(idle_ord.size(), 3u, "Protected slot must be excluded from idle evict order");
        CHECK_EQ(idle_ord[0], 1, "Uncached slot must be evicted first");
        CHECK_EQ(idle_ord[1], 2, "prefer_slot must be evicted before LRU cached");
        CHECK_EQ(idle_ord[2], 0, "LRU cached slot must be evicted last");

        const std::vector<KvSlotCandidate> act_cands = {
            {0, true, false, false, 10, 4, 1, 2},
            {1, true, false, false, 20, 6, 3, 4},
        };
        CHECK_EQ(SharedKvPageCore::pick_active_victim(act_cands, 5), 1,
                 "Active victim must pick slot solving deficit");

        // TieredKvTracker 16 KiB alignment & atomic manifest round-trip
        const auto man_path = (tmp.path / "kv_manifest.bin").string();
        TieredKvTracker tr;
        tr.configure(1024, 2048, 65536, man_path);
        KvSsdSlabRecord rec{};
        const KvPageHashKey key{1, 2, 3};
        CHECK_TRUE(tr.add_ssd_slab(key, 0, kKvSsdSlabTokens, 12345, 4, 0xDEADBEEFu, rec), "add_ssd_slab failed");
        CHECK_EQ(rec.aligned_bytes, kKvDirectAlignBytes, "SSD slab must align up to 16 KiB");
        CHECK_EQ(rec.file_offset % kKvDirectAlignBytes, 0ULL, "SSD slab offset must be 16 KiB aligned");
        CHECK_TRUE(tr.save_manifest_atomic(), "save_manifest_atomic failed");
        TieredKvTracker tr2;
        CHECK_TRUE(tr2.load_manifest(man_path), "load_manifest failed");
        const auto* found = tr2.find_ssd_slab(key);
        CHECK_TRUE(found != nullptr && found->crc32 == 0xDEADBEEFu, "Manifest round-trip mismatch");
    }

    std::printf("[PASS] test_cpu_ffn_and_shared_kv_pool\n");
}

// ============================================================================
// Test 12: Ada Lovelace sm_89 Dedicated Kernels (NVFP4 e2m1x16 GEMV + TC,
//          Q4_K 3-stage/fused-SwiGLU/Split-K, IQ3/IQ2_XXS K=512, Q4_K GPU embed,
//          non-TMA attn_prompt_sm89 & TC paged batched decode across FP16/Q8_0/Q4_1/NVFP4)
// ============================================================================
static void test_ada_sm89_kernels(const cudaDeviceProp& prop) {
    if (!(prop.major == 8 && prop.minor == 9)) {
        std::printf("[SKIP] test_ada_sm89_kernels (requires sm_89, got sm_%d%d)\n", prop.major, prop.minor);
        return;
    }

    SplitMix64 rng(0xADA89001ULL);

    // 12a. Ada NVFP4 e2m1x16_bf16x2_scaled GEMV (T=1, 2, 3) + W4 TC GEMM (T=4, 16, 32)
    {
        constexpr int K = 512, N = 64;
        const float gscale = 1.25f;
        const auto w_raw = make_valid_quant_bytes(40, K, N, rng);
        auto w_f32 = cpu_dequant_mat_all(40, w_raw, N, K);
        for (float& v : w_f32) v *= gscale;
        DeviceBuf<uint8_t> d_w(w_raw.size());
        d_w.upload(w_raw);

        std::vector<float> h_x(32 * K);
        std::vector<__nv_bfloat16> h_x_bf16(32 * K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = rng.uniform(-0.8f, 0.8f);
            h_x_bf16[i] = __float2bfloat16(h_x[i]);
        }
        DeviceBuf<float> d_x(h_x.size()), d_y(32 * N);
        DeviceBuf<__nv_bfloat16> d_x_bf16(h_x_bf16.size());
        d_x.upload(h_x);
        d_x_bf16.upload(h_x_bf16);

        for (int T : {1, 2, 3}) {
            d_y.poison_nan();
            CHECK_TRUE(ada_sm89::launch_ada_nvfp4_gemv(d_w.ptr, d_x_bf16.ptr, d_y.ptr, K, N, T, gscale, nullptr),
                       "launch_ada_nvfp4_gemv failed T=" + std::to_string(T));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            auto y_all = d_y.download();
            std::vector<float> y_sub(y_all.begin(), y_all.begin() + static_cast<size_t>(T) * N);
            check_all_finite(y_sub, "ada_nvfp4_gemv");
            check_matmul_parity_rel(w_f32, h_x, y_sub, T, N, K, 0.15, 0.02,
                                    "ada_nvfp4_gemv T=" + std::to_string(T));
        }

        DeviceBuf<kern::Q81BlockRaw> d_q8(32 * (K / 32));
        glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, 32, nullptr);
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto h_xq_f32 = cpu_dequant_q8_1_mat(d_q8.download(), 32, K);

        for (int T : {4, 16, 32}) {
            d_y.poison_nan();
            CHECK_TRUE(ada_sm89::launch_ada_nvfp4_w4_tc_gemm(d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, gscale, nullptr),
                       "launch_ada_nvfp4_w4_tc_gemm failed T=" + std::to_string(T));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            auto y_all = d_y.download();
            std::vector<float> y_sub(y_all.begin(), y_all.begin() + static_cast<size_t>(T) * N);
            check_all_finite(y_sub, "ada_nvfp4_w4_tc_gemm");
            check_matmul_parity_rel(w_f32, h_xq_f32, y_sub, T, N, K, 0.25, 0.04,
                                    "ada_nvfp4_w4_tc_gemm T=" + std::to_string(T));
        }

        // Microbenchmark NVFP4 e2m1x16 GEMV vs generic Q8_1 GEMV at real FFN shape (K=6656, N=19968, T=1)
        {
            constexpr int BK = 6656, BN = 19968;
            const auto bw = make_valid_quant_bytes(40, BK, BN, rng);
            DeviceBuf<uint8_t> d_bw(bw.size());
            d_bw.upload(bw);
            std::vector<float> bx(BK);
            std::vector<__nv_bfloat16> bx_bf(BK);
            for (int i = 0; i < BK; ++i) { bx[i] = rng.uniform(-0.5f, 0.5f); bx_bf[i] = __float2bfloat16(bx[i]); }
            DeviceBuf<float> d_bx(BK), d_by(BN);
            DeviceBuf<__nv_bfloat16> d_bx_bf(BK);
            DeviceBuf<kern::Q81BlockRaw> d_bq8(BK / 32);
            d_bx.upload(bx); d_bx_bf.upload(bx_bf);
            glimmer_quantize_q8_1(d_bx.ptr, d_bq8.ptr, BK, 1, nullptr);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            cudaEvent_t e0 = nullptr, e1 = nullptr;
            GLIMMER_CUDA_CHECK(cudaEventCreate(&e0));
            GLIMMER_CUDA_CHECK(cudaEventCreate(&e1));
            for (int i = 0; i < 5; ++i) {
                glimmer_gemv_q8_1(40, d_bw.ptr, d_bq8.ptr, d_by.ptr, BK, BN, 1, nullptr);
                ada_sm89::launch_ada_nvfp4_gemv(d_bw.ptr, d_bx_bf.ptr, d_by.ptr, BK, BN, 1, 1.0f, nullptr);
            }
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            constexpr int kIters = 40;
            GLIMMER_CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < kIters; ++i) glimmer_gemv_q8_1(40, d_bw.ptr, d_bq8.ptr, d_by.ptr, BK, BN, 1, nullptr);
            GLIMMER_CUDA_CHECK(cudaEventRecord(e1));
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_old = 0.0f;
            GLIMMER_CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));

            GLIMMER_CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < kIters; ++i) ada_sm89::launch_ada_nvfp4_gemv(d_bw.ptr, d_bx_bf.ptr, d_by.ptr, BK, BN, 1, 1.0f, nullptr);
            GLIMMER_CUDA_CHECK(cudaEventRecord(e1));
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_ada = 0.0f;
            GLIMMER_CUDA_CHECK(cudaEventElapsedTime(&ms_ada, e0, e1));
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            const double bytes = static_cast<double>(bw.size());
            std::printf("[ada_sm89] NVFP4 T=1 (6656x19968): old_q8_gemv=%.3fms (%.1f GB/s) vs ada_e2m1x16=%.3fms (%.1f GB/s, %.2fx)\n",
                        ms_old / kIters, bytes / (ms_old / kIters * 1e6),
                        ms_ada / kIters, bytes / (ms_ada / kIters * 1e6),
                        ms_old / std::max(1e-6f, ms_ada));
        }
    }

    // 12b. Ada INT8 TC dispatch (Q4_K, IQ3_XXS, IQ3_S, IQ2_XXS), Split-K (Q4_K, Q8_0), Fused Gate+Up->SwiGLU->Q8_1, GPU Q4_K Embed
    {
        constexpr int K = 1024, N = 64;
        std::vector<float> h_x(32 * K);
        for (float& v : h_x) v = rng.uniform(-0.7f, 0.7f);
        DeviceBuf<float> d_x(h_x.size()), d_y(32 * N), d_scratch(8 * 32 * N);
        d_x.upload(h_x);
        DeviceBuf<kern::Q81BlockRaw> d_q8(32 * (K / 32));
        glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, 32, nullptr);
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto h_xq_f32 = cpu_dequant_q8_1_mat(d_q8.download(), 32, K);

        for (int qt : {12, 16, 18, 21}) {
            const auto w_raw = make_valid_quant_bytes(qt, K, N, rng);
            const auto w_f32 = cpu_dequant_mat_all(qt, w_raw, N, K);
            DeviceBuf<uint8_t> d_w(w_raw.size());
            d_w.upload(w_raw);
            for (int T : {4, 16, 32}) {
                d_y.poison_nan();
                CHECK_TRUE(ada_sm89::launch_ada_tc_dispatch(qt, d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, 0, nullptr),
                           "launch_ada_tc_dispatch failed qt=" + std::to_string(qt) + " T=" + std::to_string(T));
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto y_all = d_y.download();
                std::vector<float> y_sub(y_all.begin(), y_all.begin() + static_cast<size_t>(T) * N);
                check_all_finite(y_sub, "ada_tc_dispatch");
                check_matmul_parity_rel(w_f32, h_xq_f32, y_sub, T, N, K, 0.35, 0.05,
                                        "ada_tc_dispatch qt=" + std::to_string(qt) + " T=" + std::to_string(T));
            }
        }

        // Q4_K Split-K and Q8_0 Split-K
        for (int qt : {8, 12}) {
            const auto w_raw = make_valid_quant_bytes(qt, K, N, rng);
            const auto w_f32 = cpu_dequant_mat_all(qt, w_raw, N, K);
            DeviceBuf<uint8_t> d_w(w_raw.size());
            d_w.upload(w_raw);
            d_y.poison_nan();
            const bool ok = (qt == 8)
                ? ada_sm89::launch_ada_tc_q8_0_splitk(d_w.ptr, d_q8.ptr, d_y.ptr, d_scratch.ptr, 8u * 32u * N, K, N, 16, nullptr)
                : ada_sm89::launch_ada_tc_q4k_splitk(d_w.ptr, d_q8.ptr, d_y.ptr, d_scratch.ptr, 8u * 32u * N, K, N, 16, nullptr);
            CHECK_TRUE(ok, "ada splitk failed qt=" + std::to_string(qt));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            auto y_all = d_y.download();
            std::vector<float> y_sub(y_all.begin(), y_all.begin() + static_cast<size_t>(16) * N);
            check_matmul_parity_rel(w_f32, h_xq_f32, y_sub, 16, N, K, 0.25, 0.04, "ada_splitk qt=" + std::to_string(qt));
        }

        // Fused Q4_K Gate+Up->SwiGLU->Q8_1
        {
            constexpr int FF = 256, T = 16;
            const auto wg = make_valid_quant_bytes(12, K, FF, rng);
            const auto wu = make_valid_quant_bytes(12, K, FF, rng);
            const auto wg_f = cpu_dequant_mat_all(12, wg, FF, K);
            const auto wu_f = cpu_dequant_mat_all(12, wu, FF, K);
            DeviceBuf<uint8_t> d_wg(wg.size()), d_wu(wu.size());
            d_wg.upload(wg); d_wu.upload(wu);
            DeviceBuf<kern::Q81BlockRaw> d_out_q8(T * (FF / 32));
            CHECK_TRUE(ada_sm89::launch_ada_tc_q4k_ffn_gu_swiglu_q8_1(d_wg.ptr, d_wu.ptr, d_q8.ptr, d_out_q8.ptr, K, FF, T, nullptr),
                       "launch_ada_tc_q4k_ffn_gu_swiglu_q8_1 failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto got_f = cpu_dequant_q8_1_mat(d_out_q8.download(), T, FF);
            double sum_e2 = 0.0, sum_r2 = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int n = 0; n < FF; ++n) {
                    double rg = 0.0, ru = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = h_xq_f32[static_cast<size_t>(t) * K + k];
                        rg += wg_f[static_cast<size_t>(n) * K + k] * xv;
                        ru += wu_f[static_cast<size_t>(n) * K + k] * xv;
                    }
                    const double ref = (rg / (1.0 + std::exp(-rg))) * ru;
                    const double e = got_f[static_cast<size_t>(t) * FF + n] - ref;
                    sum_e2 += e * e;
                    sum_r2 += ref * ref;
                }
            }
            const double rel = std::sqrt(sum_e2 / std::max(1e-12, sum_r2));
            CHECK_TRUE(rel <= 0.03, "ada fused ffn_gu_swiglu_q8_1 rel_err=" + std::to_string(rel));
        }

        // GPU Q4_K Embedding Gather (raw & RMSNorm, including pad=-1)
        {
            constexpr int V = 32, H = 512, T = 4;
            const auto emb_raw = make_valid_quant_bytes(12, H, V, rng);
            const auto emb_f = cpu_dequant_mat_all(12, emb_raw, V, H);
            DeviceBuf<uint8_t> d_emb(emb_raw.size());
            d_emb.upload(emb_raw);
            const std::vector<int32_t> h_ids = {3, 17, 0, -1};
            DeviceBuf<int32_t> d_ids(T);
            d_ids.upload(h_ids);
            DeviceBuf<float> d_out(T * H);
            for (bool do_rms : {false, true}) {
                d_out.poison_nan();
                CHECK_TRUE(ada_sm89::launch_ada_gather_embed_q4k(d_emb.ptr, d_ids.ptr, d_out.ptr, T, H, V, do_rms, 1e-5f, nullptr),
                           "launch_ada_gather_embed_q4k failed");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto got = d_out.download();
                for (int t = 0; t < T; ++t) {
                    const int id = h_ids[t];
                    double ss = 0.0;
                    if (id >= 0 && do_rms) {
                        for (int c = 0; c < H; ++c) {
                            const double v = emb_f[static_cast<size_t>(id) * H + c];
                            ss += v * v;
                        }
                    }
                    const double inv = (id >= 0 && do_rms) ? (1.0 / std::sqrt(ss / H + 1e-5)) : 1.0;
                    for (int c = 0; c < H; ++c) {
                        const double ref = (id >= 0) ? (emb_f[static_cast<size_t>(id) * H + c] * inv) : 0.0;
                        const double err = std::fabs(got[static_cast<size_t>(t) * H + c] - ref);
                        CHECK_TRUE(err < 1e-3, "ada_gather_embed_q4k mismatch err=" + std::to_string(err));
                    }
                }
            }
        }
    }

    // 12c. Ada Non-TMA attn_prompt_sm89 & TC paged batched decode across FP16, Q8_0, Q4_1, NVFP4
    {
        constexpr int n_head = 32, n_kv = 2, head_dim = 128, T_pf = 96;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<float> h_q(T_pf * n_head * head_dim), h_k(T_pf * n_kv * head_dim), h_v(T_pf * n_kv * head_dim);
        for (float& x : h_q) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : h_k) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : h_v) x = rng.uniform(-0.6f, 0.6f);
        DeviceBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()), d_o_ada(h_q.size()), d_o_ref(h_q.size());
        d_q.upload(h_q); d_k.upload(h_k); d_v.upload(h_v);
        DeviceBuf<float> d_qn(head_dim), d_kn(head_dim);
        d_qn.upload(std::vector<float>(head_dim, 1.0f));
        d_kn.upload(std::vector<float>(head_dim, 1.0f));
        DeviceBuf<int> d_pos(1);
        d_pos.upload(std::vector<int>{0});

        auto kv_stride_for = [&](kern::KvCacheFmt fmt) -> size_t {
            if (fmt == kern::KvCacheFmt::Fp16) return static_cast<size_t>(n_kv * head_dim * 2);
            if (fmt == kern::KvCacheFmt::Q8_0) return static_cast<size_t>(n_kv * (head_dim / 32) * 34);
            if (fmt == kern::KvCacheFmt::Q4_1) return static_cast<size_t>(kern::kv_q4_1_stride(n_kv, head_dim));
            return static_cast<size_t>(kern::kv_nvfp4_stride(n_kv, head_dim));
        };
        auto write_kv_rows = [&](kern::KvCacheFmt fmt, const float* dk, const float* dv,
                                 uint8_t* ck, uint8_t* cv, int n_rows) {
            if (fmt == kern::KvCacheFmt::Fp16) {
                kern::k_qk_norm_rope_kv<<<dim3(n_kv, n_rows), head_dim / 2>>>(
                    nullptr, dk, dv, d_qn.ptr, d_kn.ptr,
                    reinterpret_cast<__half*>(ck), reinterpret_cast<__half*>(cv),
                    d_pos.ptr, n_rows, n_head, n_kv, head_dim, 1e-5f, 10000.0f, false, 0, false);
            } else if (fmt == kern::KvCacheFmt::Q8_0) {
                kern::k_qk_norm_rope_kv8<<<dim3(n_kv, n_rows), head_dim / 2>>>(
                    nullptr, dk, dv, d_qn.ptr, d_kn.ptr,
                    reinterpret_cast<int8_t*>(ck), reinterpret_cast<int8_t*>(cv),
                    d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 10000.0f, false, 0);
            } else if (fmt == kern::KvCacheFmt::Q4_1) {
                kern::k_qk_norm_rope_kv_q4_1<<<dim3(n_kv, n_rows), 64>>>(
                    nullptr, dk, dv, d_qn.ptr, d_kn.ptr,
                    ck, cv, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 10000.0f, false, 0);
            } else {
                kern::k_qk_norm_rope_kv_nvfp4<<<dim3(n_kv, n_rows), 64>>>(
                    nullptr, dk, dv, d_qn.ptr, d_kn.ptr,
                    ck, cv, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 10000.0f, false, 0);
            }
        };

        const kern::KvCacheFmt fmts[4] = {
            kern::KvCacheFmt::Fp16, kern::KvCacheFmt::Q8_0, kern::KvCacheFmt::Q4_1, kern::KvCacheFmt::NvFp4
        };
        for (kern::KvCacheFmt fmt : fmts) {
            const size_t rb = kv_stride_for(fmt);
            DeviceBuf<uint8_t> d_ck(static_cast<size_t>(T_pf) * rb), d_cv(static_cast<size_t>(T_pf) * rb);
            d_ck.zero(); d_cv.zero();
            write_kv_rows(fmt, d_k.ptr, d_v.ptr, d_ck.ptr, d_cv.ptr, T_pf);
            d_o_ada.poison_nan(); d_o_ref.poison_nan();
            CHECK_TRUE(ada_attn::launch_ada_attn_prompt_sm89(
                static_cast<int>(fmt), d_q.ptr, d_ck.ptr, d_cv.ptr, d_o_ada.ptr,
                d_pos.ptr, T_pf, n_head, n_kv, head_dim, 0, 0, scale, prop.major, prop.minor, nullptr),
                "launch_ada_attn_prompt_sm89 failed");
            if (fmt == kern::KvCacheFmt::Fp16) {
                kern::k_gqa_attention_fp16_w<<<dim3(n_head, T_pf), 256>>>(
                    d_q.ptr, reinterpret_cast<const __half*>(d_ck.ptr), reinterpret_cast<const __half*>(d_cv.ptr),
                    d_o_ref.ptr, d_pos.ptr, n_head, n_kv, head_dim, 0, 0, true, scale);
            } else if (fmt == kern::KvCacheFmt::Q8_0) {
                kern::k_gqa_attention_q8_w<<<dim3(n_head, T_pf), 256>>>(
                    d_q.ptr, reinterpret_cast<const int8_t*>(d_ck.ptr),
                    reinterpret_cast<const int8_t*>(d_cv.ptr),
                    d_o_ref.ptr, d_pos.ptr, n_head, n_kv, head_dim, 0, 0, true, scale);
            } else if (fmt == kern::KvCacheFmt::Q4_1) {
                kern::k_gqa_attention_q4_1_w<<<dim3(n_head, T_pf), 256>>>(
                    d_q.ptr, d_ck.ptr, d_cv.ptr, d_o_ref.ptr, d_pos.ptr, n_head, n_kv, head_dim, 0, 0, true, scale);
            } else {
                kern::k_gqa_attention_nvfp4_w<<<dim3(n_head, T_pf), 256>>>(
                    d_q.ptr, d_ck.ptr, d_cv.ptr, d_o_ref.ptr, d_pos.ptr, n_head, n_kv, head_dim, 0, 0, true, scale);
            }
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto o_ada = d_o_ada.download();
            const auto o_ref = d_o_ref.download();
            double max_diff = 0.0;
            for (size_t i = 0; i < o_ada.size(); ++i) {
                CHECK_TRUE(std::isfinite(o_ada[i]), "ada_attn_prompt_sm89 non-finite");
                max_diff = std::max(max_diff, std::fabs(static_cast<double>(o_ada[i]) - static_cast<double>(o_ref[i])));
            }
            CHECK_TRUE(max_diff <= 2e-2, "ada_attn_prompt_sm89 vs ref diff=" + std::to_string(max_diff));
        }

        // Batched paged decode parity (B=8, incl. slot=-1 pad, SWA + Paged global, with attn_gate)
        constexpr int B = 8, page_tok = 64, max_pages = 4, swa_cap = 128;
        std::vector<int32_t> h_sids = {0, 1, 2, 3, 4, 5, -1, -1};
        std::vector<int32_t> h_spos = {31, 63, 75, 10, 90, 48, -1, -1};
        std::vector<int32_t> h_pt(B * max_pages, 0);
        for (int s = 0; s < B; ++s) {
            for (int p = 0; p < max_pages; ++p) h_pt[s * max_pages + p] = s * max_pages + p;
        }
        DeviceBuf<int32_t> d_sids(B), d_spos(B), d_pt(B * max_pages);
        d_sids.upload(h_sids); d_spos.upload(h_spos); d_pt.upload(h_pt);
        std::vector<float> h_qb(B * n_head * head_dim), h_gb(B * n_head * head_dim);
        for (float& x : h_qb) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : h_gb) x = rng.uniform(-1.0f, 1.0f);
        DeviceBuf<float> d_qb(h_qb.size()), d_gb(h_gb.size()), d_ob_ada(h_qb.size()), d_ob_ref(h_qb.size());
        d_qb.upload(h_qb); d_gb.upload(h_gb);

        for (kern::KvCacheFmt fmt : fmts) {
            const size_t rb = kv_stride_for(fmt);
            // Global paged KV test
            const size_t total_rows = static_cast<size_t>(B * max_pages * page_tok);
            DeviceBuf<uint8_t> d_pk(total_rows * rb), d_pv(total_rows * rb);
            // Fill KV cache with valid quantized rows at pos=0 (replicated across pages)
            DeviceBuf<float> d_kf(static_cast<size_t>(page_tok) * n_kv * head_dim);
            DeviceBuf<float> d_vf(static_cast<size_t>(page_tok) * n_kv * head_dim);
            d_kf.upload(std::vector<float>(h_k.begin(), h_k.begin() + static_cast<size_t>(page_tok) * n_kv * head_dim));
            d_vf.upload(std::vector<float>(h_v.begin(), h_v.begin() + static_cast<size_t>(page_tok) * n_kv * head_dim));
            write_kv_rows(fmt, d_kf.ptr, d_vf.ptr, d_pk.ptr, d_pv.ptr, page_tok);
            for (int pg = 1; pg < B * max_pages; ++pg) {
                GLIMMER_CUDA_CHECK(cudaMemcpy(d_pk.ptr + static_cast<size_t>(pg) * page_tok * rb, d_pk.ptr,
                                              static_cast<size_t>(page_tok) * rb, cudaMemcpyDeviceToDevice));
                GLIMMER_CUDA_CHECK(cudaMemcpy(d_pv.ptr + static_cast<size_t>(pg) * page_tok * rb, d_pv.ptr,
                                              static_cast<size_t>(page_tok) * rb, cudaMemcpyDeviceToDevice));
            }
            for (bool is_swa : {false, true}) {
                d_ob_ada.poison_nan(); d_ob_ref.poison_nan();
                const int sw_w = is_swa ? 64 : 0;
                const int s_cap = is_swa ? swa_cap : 0;
                CHECK_TRUE(ada_attn::launch_ada_attn_batched_decode_sm89(
                    static_cast<int>(fmt), d_qb.ptr, d_pk.ptr, d_pv.ptr, d_gb.ptr, d_ob_ada.ptr,
                    d_sids.ptr, d_spos.ptr, d_pt.ptr, max_pages, page_tok,
                    B, n_head, n_kv, head_dim, sw_w, s_cap, scale, prop.major, prop.minor, nullptr),
                    "launch_ada_attn_batched_decode_sm89 failed");
                kernels::launch_gqa_paged_batched_decode(
                    fmt, d_qb.ptr, d_pk.ptr, d_pv.ptr, d_gb.ptr, d_ob_ref.ptr,
                    d_sids.ptr, d_spos.ptr, d_pt.ptr, max_pages, page_tok,
                    B, n_head, n_kv, head_dim, sw_w, s_cap, scale, false, nullptr);
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto oa = d_ob_ada.download();
                const auto orf = d_ob_ref.download();
                double max_diff = 0.0;
                for (size_t i = 0; i < oa.size(); ++i) {
                    CHECK_TRUE(std::isfinite(oa[i]), "ada_attn_batched_decode non-finite");
                    max_diff = std::max(max_diff, std::fabs(static_cast<double>(oa[i]) - static_cast<double>(orf[i])));
                }
                CHECK_TRUE(max_diff <= 2e-2, "ada_attn_batched_decode diff=" + std::to_string(max_diff));
            }
        }
    }

    std::printf("[PASS] test_ada_sm89_kernels\n");
}

static void test_iq_repack_r4(const cudaDeviceProp& prop) {
    SplitMix64 rng(0xB410C455ULL);
    constexpr int K = 512;
    constexpr int N = 64;
    const int kIqTypes[] = {16, 17, 18, 19, 21, 22, 29};
    const int kTcT[] = {4, 8, 16, 32, 64};

    std::vector<float> h_x_max(64 * K);
    for (float& v : h_x_max) v = rng.uniform(-1.0f, 1.0f);
    DeviceBuf<float> d_x_max(h_x_max.size());
    d_x_max.upload(h_x_max);
    DeviceBuf<kern::Q81BlockRaw> d_q8_max(64 * (K / 32));
    glimmer_quantize_q8_1(d_x_max.ptr, d_q8_max.ptr, K, 64, nullptr);
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_q8_all = d_q8_max.download();
    const auto h_xq_f32_all = cpu_dequant_q8_1_mat(h_q8_all, 64, K);

    DeviceBuf<float> d_y(64 * N);
    DeviceBuf<float> d_scratch(8 * 64 * N);
    DeviceBuf<__half> d_f16(N * K);
    DeviceBuf<__nv_bfloat16> d_bf16(N * K);
    DeviceBuf<kern::Q81BlockRaw> d_ffn_q8(32 * (N / 32));

    const bool has_tc = (prop.major > 7) || (prop.major == 7 && prop.minor >= 5);
    for (int qt : kIqTypes) {
        const int mode = r4::repack_mode_for_qtype(qt);
        CHECK_TRUE(mode >= 0 && mode <= 5, "repack_mode_for_qtype invalid for qt=" + std::to_string(qt));
        const auto w_raw = make_valid_quant_bytes(qt, K, N, rng);
        const auto w_f32 = cpu_dequant_mat_all(qt, w_raw, N, K);
        DeviceBuf<uint8_t> d_w(w_raw.size());
        d_w.upload(w_raw);

        const size_t rbytes = r4::repack_r4_bytes(K, N);
        CHECK_TRUE(rbytes == static_cast<size_t>(N) * (K / 256) * 144u, "r4 byte count mismatch");
        DeviceBuf<uint8_t> d_r4(rbytes);
        CHECK_TRUE(r4::launch_repack_iq_to_r4(qt, d_w.ptr, d_r4.ptr, K, N, nullptr),
                   "launch_repack_iq_to_r4 failed for qt=" + std::to_string(qt));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        // 1. Lossless weight dequant check (FP16 tile dequant vs exact host dequant)
        CHECK_TRUE(r4::launch_dequant_r4_tile_fp16(mode, d_r4.ptr, d_f16.ptr, 0, N, K, nullptr),
                   "launch_dequant_r4_tile_fp16 failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto h_f16 = d_f16.download();
        double max_wdiff = 0.0;
        for (size_t i = 0; i < w_f32.size(); ++i) {
            const float got = __half2float(h_f16[i]);
            const float ref_h = __half2float(__float2half(w_f32[i]));
            max_wdiff = std::max(max_wdiff, std::fabs(static_cast<double>(got) - static_cast<double>(ref_h)));
        }
        CHECK_TRUE(max_wdiff <= 1e-4, "R4 FP16 lossless weight mismatch qt=" + std::to_string(qt) +
                                      " max_wdiff=" + std::to_string(max_wdiff));

        if (prop.major >= 8) {
            CHECK_TRUE(r4::launch_dequant_r4_tile_bf16(mode, d_r4.ptr, d_bf16.ptr, 0, N, K, nullptr),
                       "launch_dequant_r4_tile_bf16 failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto h_bf16 = d_bf16.download();
            double max_bfdiff = 0.0;
            for (size_t i = 0; i < w_f32.size(); ++i) {
                const float got = __bfloat162float(h_bf16[i]);
                const float ref_b = __bfloat162float(__float2bfloat16(w_f32[i]));
                max_bfdiff = std::max(max_bfdiff, std::fabs(static_cast<double>(got) - static_cast<double>(ref_b)));
            }
            CHECK_TRUE(max_bfdiff <= 1e-4, "R4 BF16 lossless weight mismatch qt=" + std::to_string(qt));
        }

        // 2. DP4A GEMV parity (T = 1, 4, 8, 16)
        for (int T : {1, 4, 8, 16}) {
            d_y.poison_nan();
            CHECK_TRUE(r4::launch_r4_dp4a(mode, d_r4.ptr, d_q8_max.ptr, d_y.ptr, K, N, T, nullptr),
                       "launch_r4_dp4a failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto y_full = d_y.download();
            std::vector<float> y_got(y_full.begin(), y_full.begin() + static_cast<size_t>(T) * N);
            check_all_finite(y_got, "r4_dp4a");
            check_matmul_parity_rel(w_f32, h_xq_f32_all, y_got, T, N, K, 1e-3, 1e-4,
                                    "r4_dp4a qt=" + std::to_string(qt) + " T=" + std::to_string(T));
        }

        // 3. INT8 TC GEMM parity (T = 4, 8, 16, 32, 64; both main and Split-K paths)
        if (has_tc) {
            for (int T : kTcT) {
                d_y.poison_nan();
                CHECK_TRUE(r4::launch_r4_tc(mode, d_r4.ptr, d_q8_max.ptr, d_y.ptr,
                                            d_scratch.ptr, d_scratch.count, K, N, T,
                                            prop.major, prop.minor, prop.multiProcessorCount, nullptr),
                           "launch_r4_tc failed");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto y_full = d_y.download();
                std::vector<float> y_got(y_full.begin(), y_full.begin() + static_cast<size_t>(T) * N);
                check_all_finite(y_got, "r4_tc");
                check_matmul_parity_rel(w_f32, h_xq_f32_all, y_got, T, N, K, 1e-3, 1e-4,
                                        "r4_tc qt=" + std::to_string(qt) + " T=" + std::to_string(T));
            }
        }

        // 4. Fused R4 Gate + Up + SwiGLU -> Q8_1 parity (SM80+, T = 4, 16, 32)
        if (prop.major >= 8) {
            const auto wu_raw = make_valid_quant_bytes(qt, K, N, rng);
            const auto wu_f32 = cpu_dequant_mat_all(qt, wu_raw, N, K);
            DeviceBuf<uint8_t> d_wu(wu_raw.size());
            d_wu.upload(wu_raw);
            DeviceBuf<uint8_t> d_r4u(rbytes);
            CHECK_TRUE(r4::launch_repack_iq_to_r4(qt, d_wu.ptr, d_r4u.ptr, K, N, nullptr),
                       "launch_repack_iq_to_r4 up failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            for (int T : {4, 16, 32}) {
                CHECK_TRUE(r4::launch_r4_ffn_gu_swiglu_q8_1(
                               mode, d_r4.ptr, d_r4u.ptr, d_q8_max.ptr, d_ffn_q8.ptr,
                               K, N, T, prop.major, nullptr),
                           "launch_r4_ffn_gu_swiglu_q8_1 failed");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto got_q8 = d_ffn_q8.download();
                std::vector<kern::Q81BlockRaw> got_sub(got_q8.begin(), got_q8.begin() + static_cast<size_t>(T) * (N / 32));
                const auto got_f = cpu_dequant_q8_1_mat(got_sub, T, N);
                double max_abs = 0.0, ref_max = 1e-6;
                for (int t = 0; t < T; ++t) {
                    for (int n = 0; n < N; ++n) {
                        double g = 0.0, u = 0.0;
                        for (int k = 0; k < K; ++k) {
                            const double xv = static_cast<double>(h_xq_f32_all[static_cast<size_t>(t) * K + k]);
                            g += static_cast<double>(w_f32[static_cast<size_t>(n) * K + k]) * xv;
                            u += static_cast<double>(wu_f32[static_cast<size_t>(n) * K + k]) * xv;
                        }
                        const double ref = (g / (1.0 + std::exp(-g))) * u;
                        ref_max = std::max(ref_max, std::fabs(ref));
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got_f[static_cast<size_t>(t) * N + n]) - ref));
                    }
                }
                // Q8_1 quantization error is <= 1/127 of block amax (~1.5% worst case)
                CHECK_TRUE(max_abs <= 0.03 * ref_max + 1e-3,
                           "r4_ffn_gu_swiglu_q8_1 mismatch qt=" + std::to_string(qt) +
                           " T=" + std::to_string(T) + " max_abs=" + std::to_string(max_abs) +
                           " ref_max=" + std::to_string(ref_max));
            }
        }
    }
    std::printf("[PASS] test_iq_repack_r4 (all 7 IQ* types 100%% lossless + TC/DP4A/Fused-FFN/FP16/BF16)\n");
}

static std::vector<uint8_t> make_zero_weight_q4k_mat(int N, int K) {
    const int nb = K / 256;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 144, 0);
    const uint16_t h_one = 0x3C00u; // FP16 1.0
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * 144;
            std::memcpy(blk + 0, &h_one, 2);
            std::memcpy(blk + 2, &h_one, 2);
            blk[4] = 1; blk[5] = 1; blk[6] = 1; blk[7] = 1;
            blk[8] = 1; blk[9] = 1; blk[10] = 1; blk[11] = 1;
            blk[12] = 0x11; blk[13] = 0x11; blk[14] = 0x11; blk[15] = 0x11;
            std::memset(blk + 16, 0x11, 128);
        }
    }
    return out;
}

static std::vector<float> make_cancellation_acts(int T, int K) {
    std::vector<float> h_x(static_cast<size_t>(T) * K, 0.25f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; k += 32) {
            h_x[static_cast<size_t>(t) * K + k] = 127.0f;
            h_x[static_cast<size_t>(t) * K + k + 16] = 63.0f;
        }
    }
    return h_x;
}

static void test_dp4a_t16_and_pp_parity(const cudaDeviceProp& prop) {
    if (prop.major < 6 || (prop.major == 6 && prop.minor < 1)) {
        std::printf("[SKIP] test_dp4a_t16_and_pp_parity (requires sm_61+)\n");
        return;
    }
    constexpr int K = 512;
    SplitMix64 rng(0x13572468ULL);
    for (int N : {256, 257, 1024}) {
        const auto w_bytes = make_matrix_bytes(12, K, N, rng, 0.15f);
        const auto w_ref = cpu_dequant_q4k_mat(w_bytes, N, K);
        DeviceBuf<uint8_t> d_w(w_bytes.size());
        d_w.upload(w_bytes);
        for (int T : {2, 3, 4, 5, 8, 9, 15, 16}) {
            std::vector<float> h_x(static_cast<size_t>(T) * K);
            for (float& v : h_x) v = rng.uniform(-0.6f, 0.6f);
            DeviceBuf<float> d_x(h_x.size()), d_y(static_cast<size_t>(T) * N);
            DeviceBuf<uint8_t> d_q8(static_cast<size_t>(T) * (K / 32) * sizeof(kern::Q81BlockRaw));
            d_x.upload(h_x);
            d_y.poison_nan();
            glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, T, nullptr);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            CHECK_TRUE(dp4a_sm61::launch_dp4a_t16_q4k(d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, nullptr),
                       "launch_dp4a_t16_q4k returned false");
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            check_matmul_parity(w_ref, h_x, d_y.download(), T, N, K, 0.35, 0.05,
                                ("dp4a_t16 N=" + std::to_string(N) + " T=" + std::to_string(T)).c_str());
        }
    }
    // Zero-weight cancellation & misaligned-pointer rejection for dp4a_t16 and dp4a_pp.
    for (int mode = 0; mode < 2; ++mode) {
        const int Kc = 256, Nc = 64, Tc = (mode == 0) ? 4 : 17;
        const auto w_zero = make_zero_weight_q4k_mat(Nc, Kc);
        const auto x_canc = make_cancellation_acts(Tc, Kc);
        DeviceBuf<uint8_t> d_w(w_zero.size() + 16);
        d_w.upload(w_zero.data(), w_zero.size());
        DeviceBuf<float> d_x(x_canc.size()), d_y(static_cast<size_t>(Tc) * Nc);
        DeviceBuf<uint8_t> d_q8(static_cast<size_t>(Tc) * (Kc / 32) * sizeof(kern::Q81BlockRaw));
        d_x.upload(x_canc);
        d_y.poison_nan();
        glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, Kc, Tc, nullptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        const bool ok = (mode == 0)
            ? dp4a_sm61::launch_dp4a_t16_q4k(d_w.ptr, d_q8.ptr, d_y.ptr, Kc, Nc, Tc, nullptr)
            : dp4a_sm61::launch_dp4a_prefill_q4k(d_w.ptr, d_q8.ptr, d_y.ptr, Kc, Nc, Tc, nullptr);
        CHECK_TRUE(ok, "dp4a zero-weight cancellation launch failed");
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto y = d_y.download();
        check_all_finite(y, "dp4a cancellation");
        for (float v : y) CHECK_TRUE(std::fabs(v) < 1e-4f, "dp4a zero-weight cancellation failed: got " + std::to_string(v));

        std::vector<float> sentinel(static_cast<size_t>(Tc) * Nc, 42.0f);
        d_y.upload(sentinel);
        const bool bad = (mode == 0)
            ? dp4a_sm61::launch_dp4a_t16_q4k(d_w.ptr + 1, d_q8.ptr, d_y.ptr, Kc, Nc, Tc, nullptr)
            : dp4a_sm61::launch_dp4a_prefill_q4k(d_w.ptr + 1, d_q8.ptr, d_y.ptr, Kc, Nc, Tc, nullptr);
        CHECK_TRUE(!bad, "dp4a must reject misaligned weights");
        const auto y_after = d_y.download();
        for (float v : y_after) CHECK_TRUE(v == 42.0f, "dp4a mutated output on rejected alignment");
    }
    struct PpShape { int N; int T; };
    const PpShape shapes[] = {
        {64, 17}, {65, 17}, {256, 32}, {512, 32}, {512, 33}, {513, 33},
        {640, 32}, {640, 33}, {640, 64}, {640, 128}, {1921, 127}, {4096, 64},
    };
    for (const auto& s : shapes) {
        const auto w_bytes = make_matrix_bytes(12, K, s.N, rng, 0.15f);
        const auto w_ref = cpu_dequant_q4k_mat(w_bytes, s.N, K);
        DeviceBuf<uint8_t> d_w(w_bytes.size());
        d_w.upload(w_bytes);
        std::vector<float> h_x(static_cast<size_t>(s.T) * K);
        for (float& v : h_x) v = rng.uniform(-0.6f, 0.6f);
        DeviceBuf<float> d_x(h_x.size()), d_y(static_cast<size_t>(s.T) * s.N);
        DeviceBuf<uint8_t> d_q8(static_cast<size_t>(s.T) * (K / 32) * sizeof(kern::Q81BlockRaw));
        d_x.upload(h_x);
        d_y.poison_nan();
        glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, s.T, nullptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        CHECK_TRUE(dp4a_sm61::launch_dp4a_prefill_q4k(d_w.ptr, d_q8.ptr, d_y.ptr, K, s.N, s.T, nullptr),
                   "launch_dp4a_prefill_q4k returned false");
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        check_matmul_parity(w_ref, h_x, d_y.download(), s.T, s.N, K, 0.35, 0.05,
                            ("dp4a_pp N=" + std::to_string(s.N) + " T=" + std::to_string(s.T)).c_str());
    }
    std::printf("[PASS] test_dp4a_t16_and_pp_parity\n");
}

static void test_kv_flash_fp32_prefill_causal_isolation(const cudaDeviceProp& prop) {
    constexpr int n_head = 32, n_kv = 2, head_dim = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    SplitMix64 rng(0x55AA1234ULL);
    struct AttnCase { int T; int pos0; int sw_win; int kv_cap; };
    const AttnCase cases[] = {
        {17, 0,   0,  0},
        {37, 113, 48, 128},
    };
    std::vector<float> one_d(head_dim, 1.0f);
    DeviceBuf<float> d_norm(head_dim);
    d_norm.upload(one_d);

    for (const auto& ac : cases) {
        const int kv_rows = (ac.kv_cap > 0) ? ac.kv_cap : (ac.pos0 + ac.T + 16);
        std::vector<float> h_q(static_cast<size_t>(ac.T) * n_head * head_dim);
        std::vector<float> h_k(static_cast<size_t>(ac.T) * n_kv * head_dim);
        std::vector<float> h_v(static_cast<size_t>(ac.T) * n_kv * head_dim);
        for (float& x : h_q) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : h_k) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : h_v) x = rng.uniform(-1.5f, 1.5f);
        auto h_k2 = h_k, h_v2 = h_v;
        for (size_t i = static_cast<size_t>(10) * n_kv * head_dim; i < h_k2.size(); ++i) {
            h_k2[i] = rng.uniform(-1.5f, 1.5f);
            h_v2[i] = rng.uniform(-1.5f, 1.5f);
        }
        DeviceBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()), d_got(h_q.size());
        DeviceBuf<int> d_pos(1);
        d_pos.upload(&ac.pos0, 1);

        // Pre-populate prefix [0..pos0) if pos0 > 0.
        std::vector<float> h_pre_k, h_pre_v;
        DeviceBuf<float> d_pre_k(ac.pos0 > 0 ? static_cast<size_t>(ac.pos0) * n_kv * head_dim : 1);
        DeviceBuf<float> d_pre_v(ac.pos0 > 0 ? static_cast<size_t>(ac.pos0) * n_kv * head_dim : 1);
        int zero_pos = 0;
        DeviceBuf<int> d_zero(1);
        d_zero.upload(&zero_pos, 1);
        if (ac.pos0 > 0) {
            h_pre_k.resize(static_cast<size_t>(ac.pos0) * n_kv * head_dim);
            h_pre_v.resize(static_cast<size_t>(ac.pos0) * n_kv * head_dim);
            for (float& x : h_pre_k) x = rng.uniform(-1.0f, 1.0f);
            for (float& x : h_pre_v) x = rng.uniform(-1.0f, 1.0f);
            d_pre_k.upload(h_pre_k);
            d_pre_v.upload(h_pre_v);
        }

        if (prop.major < 8) {
            const int stride8 = kern::kv8_stride(n_kv, head_dim);
            DeviceBuf<int8_t> d_k8(static_cast<size_t>(kv_rows) * stride8);
            DeviceBuf<int8_t> d_v8(static_cast<size_t>(kv_rows) * stride8);
            if (ac.pos0 > 0) {
                kern::k_qk_norm_rope_kv8<<<dim3(n_kv, ac.pos0), head_dim / 2>>>(
                    nullptr, d_pre_k.ptr, d_pre_v.ptr, d_norm.ptr, d_norm.ptr,
                    d_k8.ptr, d_v8.ptr, d_zero.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
            }
            d_q.upload(h_q); d_k.upload(h_k); d_v.upload(h_v);
            d_got.poison_nan();
            kern::k_qk_norm_rope_kv8<<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                d_k8.ptr, d_v8.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
            kern::k_gqa_flash_prefill_q8<<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                d_q.ptr, d_k8.ptr, d_v8.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto base_out = d_got.download();
            check_all_finite(base_out, "k_gqa_flash_prefill_q8");

            d_q.upload(h_q); d_k.upload(h_k2); d_v.upload(h_v2);
            d_got.poison_nan();
            kern::k_qk_norm_rope_kv8<<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                d_k8.ptr, d_v8.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
            kern::k_gqa_flash_prefill_q8<<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                d_q.ptr, d_k8.ptr, d_v8.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto pert_out = d_got.download();
            check_all_finite(pert_out, "k_gqa_flash_prefill_q8 causal_isolation");
            const size_t prefix = static_cast<size_t>(10) * n_head * head_dim;
            for (size_t i = 0; i < prefix; ++i) {
                CHECK_TRUE(pert_out[i] == base_out[i], "k_gqa_flash_prefill_q8 causal isolation violated");
            }
            bool suffix_changed = false;
            for (size_t i = prefix; i < pert_out.size(); ++i) {
                if (pert_out[i] != base_out[i]) { suffix_changed = true; break; }
            }
            CHECK_TRUE(suffix_changed, "k_gqa_flash_prefill_q8 causal isolation positive control failed");
        }

        for (int is_q5 = 0; is_q5 <= 1; ++is_q5) {
            const int strideq = kern::kvq_stride(n_kv, head_dim, is_q5 != 0);
            DeviceBuf<uint8_t> d_kq(static_cast<size_t>(kv_rows) * strideq);
            DeviceBuf<uint8_t> d_vq(static_cast<size_t>(kv_rows) * strideq);
            if (ac.pos0 > 0) {
                if (is_q5) {
                    kern::k_qk_norm_rope_kvq<true><<<dim3(n_kv, ac.pos0), head_dim / 2>>>(
                        nullptr, d_pre_k.ptr, d_pre_v.ptr, d_norm.ptr, d_norm.ptr,
                        d_kq.ptr, d_vq.ptr, d_zero.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                } else {
                    kern::k_qk_norm_rope_kvq<false><<<dim3(n_kv, ac.pos0), head_dim / 2>>>(
                        nullptr, d_pre_k.ptr, d_pre_v.ptr, d_norm.ptr, d_norm.ptr,
                        d_kq.ptr, d_vq.ptr, d_zero.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                }
            }
            d_q.upload(h_q); d_k.upload(h_k); d_v.upload(h_v);
            d_got.poison_nan();
            if (is_q5) {
                kern::k_qk_norm_rope_kvq<true><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                    d_kq.ptr, d_vq.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                kern::k_gqa_flash_prefill_kvq<true><<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                    d_q.ptr, d_kq.ptr, d_vq.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            } else {
                kern::k_qk_norm_rope_kvq<false><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                    d_kq.ptr, d_vq.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                kern::k_gqa_flash_prefill_kvq<false><<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                    d_q.ptr, d_kq.ptr, d_vq.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            }
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto base_out = d_got.download();
            check_all_finite(base_out, is_q5 ? "kvq<Q5>" : "kvq<Q4>");

            d_q.upload(h_q); d_k.upload(h_k2); d_v.upload(h_v2);
            d_got.poison_nan();
            if (is_q5) {
                kern::k_qk_norm_rope_kvq<true><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                    d_kq.ptr, d_vq.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                kern::k_gqa_flash_prefill_kvq<true><<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                    d_q.ptr, d_kq.ptr, d_vq.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            } else {
                kern::k_qk_norm_rope_kvq<false><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                    d_kq.ptr, d_vq.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                kern::k_gqa_flash_prefill_kvq<false><<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                    d_q.ptr, d_kq.ptr, d_vq.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            }
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto pert_out = d_got.download();
            check_all_finite(pert_out, is_q5 ? "kvq<Q5> causal_isolation" : "kvq<Q4> causal_isolation");
            const size_t prefix = static_cast<size_t>(10) * n_head * head_dim;
            for (size_t i = 0; i < prefix; ++i) {
                CHECK_TRUE(pert_out[i] == base_out[i],
                           is_q5 ? "kvq<Q5> causal isolation violated" : "kvq<Q4> causal isolation violated");
            }
            bool suffix_changed = false;
            for (size_t i = prefix; i < pert_out.size(); ++i) {
                if (pert_out[i] != base_out[i]) { suffix_changed = true; break; }
            }
            CHECK_TRUE(suffix_changed,
                       is_q5 ? "kvq<Q5> causal isolation positive control failed"
                             : "kvq<Q4> causal isolation positive control failed");
        }
    }
    std::printf("[PASS] test_kv_flash_fp32_prefill_causal_isolation\n");
}

static void test_image_placeholder_policy() {
    CHECK_TRUE(image_placeholder_error(0, 0) == nullptr, "0,0 must pass");
    CHECK_TRUE(image_placeholder_error(0, 1) == nullptr, "0,1 head fallback must pass");
    CHECK_TRUE(image_placeholder_error(1, 1) == nullptr, "1,1 must pass");
    CHECK_TRUE(image_placeholder_error(2, 2) == nullptr, "2,2 must pass");
    CHECK_TRUE(image_placeholder_error(0, 2) != nullptr, "0,2 must fail");
    CHECK_TRUE(image_placeholder_error(1, 2) != nullptr, "1,2 must fail");
    CHECK_TRUE(image_placeholder_error(2, 1) != nullptr, "2,1 must fail");
    std::printf("[PASS] test_image_placeholder_policy\n");
}

static void test_vision_cuda_parity() {
    SplitMix64 rng(0xB16F00DULL);
    // 1. bf16_gemm_tiled parity + x_staged reuse.
    const int T = 45, K = 96, N = 77;
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    std::vector<float> w_f32(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        const float v = rng.uniform(-0.8f, 0.8f);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        w_bf16[i] = static_cast<uint16_t>(bits >> 16);
        const uint32_t back = static_cast<uint32_t>(w_bf16[i]) << 16;
        std::memcpy(&w_f32[i], &back, 4);
    }
    std::vector<float> x(static_cast<size_t>(T) * K);
    for (float& v : x) v = rng.uniform(-1.0f, 1.0f);
    std::vector<float> y_gpu(static_cast<size_t>(T) * N, 0.0f);
    std::vector<float> y_gpu2(static_cast<size_t>(T) * N, 0.0f);
    CHECK_TRUE(vision_cuda::linear_bf16(w_bf16.data(), w_bf16.data(), K, N, x.data(), y_gpu.data(), T, false),
               "vision_cuda::linear_bf16 cold failed");
    CHECK_TRUE(vision_cuda::has_cached_weight(w_bf16.data()), "vision_cuda weight not cached");
    CHECK_TRUE(vision_cuda::linear_bf16(w_bf16.data(), nullptr, K, N, x.data(), y_gpu2.data(), T, true),
               "vision_cuda::linear_bf16 staged failed");
    check_matmul_parity(w_f32, x, y_gpu, T, N, K, 1e-4, 1e-4, "vision_cuda::linear_bf16");
    for (size_t i = 0; i < y_gpu.size(); ++i) {
        CHECK_TRUE(y_gpu[i] == y_gpu2[i], "vision_cuda staged reuse mismatch");
    }

    // 2. attn_heads_kernel parity vs CPU reference.
    const int P = 41, n_head = 4, D = 96, H = n_head * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> q(static_cast<size_t>(P) * H), k(static_cast<size_t>(P) * H), v(static_cast<size_t>(P) * H);
    for (float& e : q) e = rng.uniform(-0.7f, 0.7f);
    for (float& e : k) e = rng.uniform(-0.7f, 0.7f);
    for (float& e : v) e = rng.uniform(-0.7f, 0.7f);
    std::vector<float> o_gpu(static_cast<size_t>(P) * H, 0.0f);
    std::vector<float> o_cpu(static_cast<size_t>(P) * H, 0.0f);
    CHECK_TRUE(vision_cuda::attention_heads(q.data(), k.data(), v.data(), o_gpu.data(), P, H, D, n_head, scale),
               "vision_cuda::attention_heads failed");
    for (int hd = 0; hd < n_head; ++hd) {
        const int d0 = hd * D;
        std::vector<float> scores(static_cast<size_t>(P));
        for (int t = 0; t < P; ++t) {
            const float* qt = q.data() + static_cast<size_t>(t) * H + d0;
            float mx = -std::numeric_limits<float>::infinity();
            for (int s = 0; s < P; ++s) {
                const float* ks = k.data() + static_cast<size_t>(s) * H + d0;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qt[d] * ks[d];
                scores[s] = dot * scale;
                if (scores[s] > mx) mx = scores[s];
            }
            float sum = 0.0f;
            for (int s = 0; s < P; ++s) { scores[s] = std::exp(scores[s] - mx); sum += scores[s]; }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            float* ot = o_cpu.data() + static_cast<size_t>(t) * H + d0;
            for (int s = 0; s < P; ++s) {
                const float w = scores[s] * inv;
                const float* vs = v.data() + static_cast<size_t>(s) * H + d0;
                for (int d = 0; d < D; ++d) ot[d] += w * vs[d];
            }
        }
    }
    check_all_finite(o_gpu, "vision_cuda::attention_heads");
    double max_err = 0.0;
    for (size_t i = 0; i < o_gpu.size(); ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(o_gpu[i]) - static_cast<double>(o_cpu[i])));
    }
    CHECK_TRUE(max_err < 1e-4, "vision_cuda::attention_heads max_err=" + std::to_string(max_err));
    vision_cuda::clear_cache();
    CHECK_TRUE(!vision_cuda::has_cached_weight(w_bf16.data()), "vision_cuda::clear_cache did not clear");
    std::printf("[PASS] test_vision_cuda_parity (bf16_gemm_tiled + attn_heads_kernel max_err=%.2e)\n", max_err);
}

// A small random encoder: encode_tower against the single operations above with the host's steps between them.
static void test_vision_tower_parity() {
    SplitMix64 rng(0x70E4ULL);
    const int gw = 6, gh = 4, P = gw * gh, H = 128, heads = 2, D = H / heads, I = 1024, L = 2, M = 2, Q = D / 4;
    std::list<std::vector<uint16_t>> mats;
    std::list<std::vector<float>> vecs;
    const auto vec = [&](int n) {
        vecs.emplace_back(static_cast<size_t>(n));
        for (float& v : vecs.back()) v = rng.uniform(-0.5f, 0.5f);
        return vecs.back().data();
    };
    const auto mat = [&](int n_in, int n_out, bool bias) {
        mats.emplace_back(static_cast<size_t>(n_in) * n_out);
        for (uint16_t& w : mats.back()) {
            const float v = rng.uniform(-0.1f, 0.1f);
            std::memcpy(&w, reinterpret_cast<const char*>(&v) + 2, 2);
        }
        return vision_cuda::TowerMatrix{mats.back().data(), n_in, n_out, bias ? vec(n_out) : nullptr};
    };
    std::vector<vision_cuda::TowerLayer> layers;
    for (int l = 0; l < L; ++l) {
        layers.push_back({vec(H), vec(H), vec(H), vec(H), mat(H, H, true), mat(H, H, true), mat(H, H, true), mat(H, H, true),
                          mat(H, I, true), mat(I, H, true)});
    }
    const float *rcos = vec(gw * Q), *rsin = vec(gw * Q), *post_w = vec(H), *post_b = vec(H);
    const vision_cuda::TowerView tw{gw, gh, H, I, heads, L, M, 1e-5f, rcos, rsin, post_w, post_b, layers.data(),
                                    {mat(M * M * H, 96, false), mat(96, 80, false), mat(80, 112, false)}};
    std::vector<float> x(static_cast<size_t>(P) * H), got(static_cast<size_t>(P / (M * M)) * 112);
    for (float& v : x) v = rng.uniform(-1.0f, 1.0f);
    CHECK_TRUE(vision_cuda::encode_tower(tw, x.data(), got.data(),
                                         [](const vision_cuda::TowerMatrix& m) { return static_cast<const uint16_t*>(m.key); },
                                         [] { return false; }), "encode_tower failed");

    const auto mul = [&](const vision_cuda::TowerMatrix& m, const std::vector<float>& in) {
        const int T = static_cast<int>(in.size()) / m.n_in;
        std::vector<float> y(static_cast<size_t>(T) * m.n_out);
        CHECK_TRUE(vision_cuda::linear_bf16(m.key, static_cast<const uint16_t*>(m.key), m.n_in, m.n_out, in.data(), y.data(), T, false), "linear_bf16");
        for (size_t i = 0; m.bias && i < y.size(); ++i) y[i] += m.bias[i % static_cast<size_t>(m.n_out)];
        return y;
    };
    const auto norm = [&](const std::vector<float>& in, const float* w, const float* b, int n) {
        std::vector<float> y(in);
        for (size_t r = 0; r < y.size(); r += static_cast<size_t>(n)) {
            double mean = 0.0, sq = 0.0;
            for (int i = 0; w && i < n; ++i) mean += in[r + i] / static_cast<double>(n);
            for (int i = 0; i < n; ++i) sq += (in[r + i] - mean) * (in[r + i] - mean) / n;
            for (int i = 0; i < n; ++i) y[r + i] = static_cast<float>((in[r + i] - mean) / std::sqrt(sq + 1e-5) * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f));
        }
        return y;
    };
    const auto gelu = [](std::vector<float> v) { for (float& e : v) e = 0.5f * e * (1.0f + std::erf(e * 0.70710678f)); return v; };
    const auto rope = [&](std::vector<float>& v) {
        for (int t = 0; t < P; ++t) for (int p = 0; p < H / 2; ++p) {
            const int in_head = p % (2 * Q), at = (in_head < Q ? t % gw : t / gw) * Q + in_head % Q;
            float *e = v.data() + t * H + 2 * p, a = e[0], b = e[1];
            e[0] = a * rcos[at] - b * rsin[at];
            e[1] = a * rsin[at] + b * rcos[at];
        }
    };
    for (const auto& l : layers) {
        const auto n1 = norm(x, l.ln1_w, l.ln1_b, H);
        auto q = mul(l.q, n1), k = mul(l.k, n1), v = mul(l.v, n1), o = v;
        rope(q);
        rope(k);
        CHECK_TRUE(vision_cuda::attention_heads(q.data(), k.data(), v.data(), o.data(), P, H, D, heads, 1.0f / std::sqrt(static_cast<float>(D))), "attention_heads");
        o = mul(l.out, o);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
        o = mul(l.down, gelu(mul(l.up, norm(x, l.ln2_w, l.ln2_b, H))));
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
    }
    x = norm(x, post_w, post_b, H);
    std::vector<float> merged(x.size());
    for (int tok = 0; tok < P / (M * M); ++tok) for (int s = 0; s < M * M; ++s) for (int c = 0; c < H; ++c) {
        merged[static_cast<size_t>(tok * M * M * H + c * M * M + s)] =
            x[static_cast<size_t>(((tok / (gw / M) * M + s / M) * gw + tok % (gw / M) * M + s % M) * H + c)];
    }
    const auto want = norm(mul(tw.mm[2], gelu(mul(tw.mm[1], gelu(mul(tw.mm[0], merged))))), nullptr, nullptr, 112);
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    CHECK_TRUE(worst < 1e-4, "encode_tower worst error " + std::to_string(worst));
    vision_cuda::clear_cache();
    std::printf("[PASS] test_vision_tower_parity (worst error %.2e)\n", worst);
}

static void test_vision_cuda_fast_q8_window_and_f16_patch(const TempDir& tmp, const cudaDeviceProp& prop) {
    if (prop.major < 8) {
        std::printf("[SKIP] test_vision_cuda_fast_q8_window_and_f16_patch (requires sm_80+)\n");
        return;
    }
    using namespace strata::glimmer::vision_detail;

    // 1. #11779 Q8_0 + Q4_K weight staging parity vs F32 reference in Stream2Slot & Resident modes.
    {
        constexpr int H = 64, I = 256, L = 3, grid = 8;
        SplitMix64 rng(0x8142u);
        std::vector<float> x(static_cast<size_t>(grid * grid) * H), ones(H, 1.0f), zeros(I, 0.0f);
        for (float& v : x) v = rng.uniform(-1.0f, 1.0f);
        std::vector<std::vector<uint8_t>> packed;
        std::vector<std::vector<float>> expanded;
        auto add_mat = [&](int qtype, int in, int out, TensorView& qv, TensorView& fv) {
            packed.push_back(make_matrix_bytes(qtype, in, out, rng));
            const auto& raw = packed.back();
            std::vector<float> exp(static_cast<size_t>(in) * out);
            const size_t rb = raw.size() / static_cast<size_t>(out);
            for (int r = 0; r < out; ++r) {
                CHECK_TRUE(strata::glimmer::dequant_row(qtype, raw.data() + static_cast<size_t>(r) * rb,
                                                        exp.data() + static_cast<size_t>(r) * in, in),
                           "dequant_row failed");
            }
            expanded.push_back(std::move(exp));
            qv = {raw.data(), qtype, in, out, rb};
            fv = {reinterpret_cast<const uint8_t*>(expanded.back().data()), 0, in, out, static_cast<size_t>(in) * sizeof(float)};
        };
        LayerView qlayers[L], flayers[L];
        for (int i = 0; i < L; ++i) {
            auto& q = qlayers[i];
            auto& f = flayers[i];
            q.ln1_w = q.ln2_w = ones.data();
            q.ln1_b = q.ln2_b = q.q_b = q.k_b = q.v_b = q.out_b = q.ffn_up_b = q.ffn_down_b = zeros.data();
            f = q;
            add_mat(8, H, H, q.q_w, f.q_w);
            add_mat(8, H, H, q.k_w, f.k_w);
            add_mat(8, H, H, q.v_w, f.v_w);
            add_mat(8, H, H, q.out_w, f.out_w);
            add_mat(8, H, I, q.ffn_up_w, f.ffn_up_w);
            add_mat(12, I, H, q.ffn_down_w, f.ffn_down_w); // Q4_K (mmproj-INT4)
        }
        ModelView qm{};
        qm.n_embd = H; qm.n_ff = I; qm.n_layers = L; qm.n_head = 2; qm.merge_size = 2; qm.proj_dim = H;
        qm.pre_ln_w = qm.post_ln_w = ones.data();
        qm.pre_ln_b = qm.post_ln_b = zeros.data();
        ModelView fm = qm;
        qm.layers = qlayers;
        fm.layers = flayers;
        add_mat(8, 4 * H, I, qm.mm0, fm.mm0);
        add_mat(12, I, I, qm.mm1, fm.mm1);
        add_mat(8, I, H, qm.mm2, fm.mm2);

        for (VisionGpuMode m : {VisionGpuMode::Stream2Slot, VisionGpuMode::Resident}) {
            CudaVisionStatePtr sq, sf;
            GpuResult rq, rf;
            std::string err;
            CHECK_TRUE(cuda_vision_encode(qm, x.data(), grid, grid, m, true, sq, rq, err, 0), "q8/q4k encode: " + err);
            CHECK_TRUE(cuda_vision_encode(fm, x.data(), grid, grid, m, true, sf, rf, err, 0), "f32 ref encode: " + err);
            CHECK_EQ(rq.proj_out.size(), rf.proj_out.size(), "q8/q4k output size");
            double max_d = 0.0;
            for (size_t i = 0; i < rq.proj_out.size(); ++i) {
                max_d = std::max(max_d, std::fabs(static_cast<double>(rq.proj_out[i]) - static_cast<double>(rf.proj_out[i])));
            }
            CHECK_TRUE(max_d < 1e-4, "Q8_0/Q4_K vs F32 max_d=" + std::to_string(max_d));
        }

        // Stop cancellation check.
        CudaVisionStatePtr sc;
        GpuResult rc;
        std::string cerr;
        std::function<bool()> cancel_now = []() { return true; };
        CHECK_TRUE(!cuda_vision_encode(qm, x.data(), grid, grid, VisionGpuMode::Stream2Slot, false, sc, rc, cerr, 0, &cancel_now),
                   "cancelled encode must return false");
        CHECK_EQ(cerr, std::string("cancelled"), "cancelled encode err mismatch");
    }

    // 2. #11287 32x32 Window Attention + #11568 F16 Patch Embeddings parity vs CPU reference (grid=36x34, 4 unequal windows, 5 layers).
    {
        constexpr int P = 4, M = 2, gw = 36, gh = 34, H = 32, I = 64, L = 5, heads = 2, pd = 32;
        constexpr int img_w = gw * P, img_h = gh * P; // 144x136 -> grid 36x34 (> 32 on both axes -> 4 unequal windows!)
        SplitMix64 rng(0x11287u);
        auto make_f32_vec = [&](size_t n, float lo, float hi) {
            std::vector<float> v(n);
            for (float& x : v) x = rng.uniform(lo, hi);
            return v;
        };
        auto add_f32 = [&](GgufWriter& w, const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& v) {
            std::vector<uint8_t> b(v.size() * 4);
            std::memcpy(b.data(), v.data(), b.size());
            w.add_tensor(name, dims, 0, b);
        };
        auto add_f16 = [&](GgufWriter& w, const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& v) {
            std::vector<uint16_t> h(v.size());
            for (size_t i = 0; i < v.size(); ++i) h[i] = __half_as_ushort(__float2half(v[i]));
            std::vector<uint8_t> b(h.size() * 2);
            std::memcpy(b.data(), h.data(), b.size());
            w.add_tensor(name, dims, 1, b);
        };
        auto build_mmproj = [&](const std::filesystem::path& path, bool f16_patch, const std::vector<float>& pw,
                                const std::vector<float>& pos_w, const std::vector<float>& ln_w, const std::vector<float>& ln_b,
                                const std::vector<std::vector<float>>& layer_ws, const std::vector<float>& m0,
                                const std::vector<float>& m1, const std::vector<float>& m2) {
            GgufWriter w;
            w.add_u32("clip.vision.projection_dim", pd);
            w.add_u32("clip.vision.image_size", std::max(img_w, img_h));
            w.add_u32("clip.vision.patch_size", P);
            w.add_u32("clip.vision.embedding_length", H);
            w.add_u32("clip.vision.feed_forward_length", I);
            w.add_u32("clip.vision.block_count", L);
            w.add_u32("clip.vision.attention.head_count", heads);
            w.add_u32("clip.vision.spatial_merge_size", M);
            w.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
            if (f16_patch) add_f16(w, "v.patch_embd.weight", {P, P, 3, H}, pw);
            else add_f32(w, "v.patch_embd.weight", {P, P, 3, H}, pw);
            add_f32(w, "v.position_embd.weight", {H, 16}, pos_w);
            add_f32(w, "v.pre_ln.weight", {H}, ln_w);
            add_f32(w, "v.pre_ln.bias", {H}, ln_b);
            add_f32(w, "v.post_ln.weight", {H}, ln_w);
            add_f32(w, "v.post_ln.bias", {H}, ln_b);
            for (int l = 0; l < L; ++l) {
                const std::string p = "v.blk." + std::to_string(l) + ".";
                add_f32(w, p + "ln1.weight", {H}, ln_w);
                add_f32(w, p + "ln1.bias", {H}, ln_b);
                add_f32(w, p + "ln2.weight", {H}, ln_w);
                add_f32(w, p + "ln2.bias", {H}, ln_b);
                add_f32(w, p + "attn_q.weight", {H, H}, layer_ws[l * 6 + 0]);
                add_f32(w, p + "attn_q.bias", {H}, ln_b);
                add_f32(w, p + "attn_k.weight", {H, H}, layer_ws[l * 6 + 1]);
                add_f32(w, p + "attn_k.bias", {H}, ln_b);
                add_f32(w, p + "attn_v.weight", {H, H}, layer_ws[l * 6 + 2]);
                add_f32(w, p + "attn_v.bias", {H}, ln_b);
                add_f32(w, p + "attn_out.weight", {H, H}, layer_ws[l * 6 + 3]);
                add_f32(w, p + "attn_out.bias", {H}, ln_b);
                add_f32(w, p + "ffn_up.weight", {H, I}, layer_ws[l * 6 + 4]);
                add_f32(w, p + "ffn_up.bias", {I}, std::vector<float>(I, 0.0f));
                add_f32(w, p + "ffn_down.weight", {I, H}, layer_ws[l * 6 + 5]);
                add_f32(w, p + "ffn_down.bias", {H}, ln_b);
            }
            add_f32(w, "mm.0.weight", {4 * H, I}, m0);
            add_f32(w, "mm.1.weight", {I, I}, m1);
            add_f32(w, "mm.2.weight", {I, pd}, m2);
            w.write_to(path);
        };
        std::vector<float> pw = make_f32_vec(3 * P * P * H, -0.2f, 0.2f);
        for (float& v : pw) v = __half2float(__float2half(v)); // exact representable in F16
        auto pos_w = make_f32_vec(16 * H, -0.1f, 0.1f);
        std::vector<float> ln_w(H, 1.0f), ln_b(H, 0.0f);
        std::vector<std::vector<float>> lws;
        for (int l = 0; l < L; ++l) {
            lws.push_back(make_f32_vec(H * H, -0.15f, 0.15f));
            lws.push_back(make_f32_vec(H * H, -0.15f, 0.15f));
            lws.push_back(make_f32_vec(H * H, -0.15f, 0.15f));
            lws.push_back(make_f32_vec(H * H, -0.15f, 0.15f));
            lws.push_back(make_f32_vec(H * I, -0.15f, 0.15f));
            lws.push_back(make_f32_vec(I * H, -0.15f, 0.15f));
        }
        auto m0 = make_f32_vec(4 * H * I, -0.1f, 0.1f);
        auto m1 = make_f32_vec(I * I, -0.1f, 0.1f);
        auto m2 = make_f32_vec(I * pd, -0.1f, 0.1f);

        const auto p_f32 = tmp.path / "mmproj_win_f32.gguf";
        const auto p_f16 = tmp.path / "mmproj_win_f16.gguf";
        build_mmproj(p_f32, false, pw, pos_w, ln_w, ln_b, lws, m0, m1, m2);
        build_mmproj(p_f16, true,  pw, pos_w, ln_w, ln_b, lws, m0, m1, m2);

        // Synthesize uncompressed 24-bit BMP (img_w x img_h) with high-frequency spatial pattern.
        const int row_stride = (img_w * 3 + 3) & ~3;
        const uint32_t pix_sz = static_cast<uint32_t>(row_stride * img_h);
        const uint32_t file_sz = 54u + pix_sz;
        std::vector<uint8_t> bmp(file_sz, 0u);
        bmp[0] = 'B'; bmp[1] = 'M';
        auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(bmp.data() + off, &v, 4); };
        auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(bmp.data() + off, &v, 2); };
        wr32(2, file_sz); wr32(10, 54u); wr32(14, 40u); wr32(18, img_w); wr32(22, img_h);
        wr16(26, 1u); wr16(28, 24u); wr32(34, pix_sz);
        for (int y = 0; y < img_h; ++y) {
            for (int x = 0; x < img_w; ++x) {
                const size_t o = 54u + static_cast<size_t>(y) * row_stride + static_cast<size_t>(x) * 3u;
                bmp[o + 0] = static_cast<uint8_t>((x * 7 + y * 3) & 255);
                bmp[o + 1] = static_cast<uint8_t>((x * 5 + y * 11) & 255);
                bmp[o + 2] = static_cast<uint8_t>((x * 13 + y * 17) & 255);
            }
        }

        GlimmerVision v_cpu, v_gpu, v_f16;
        std::string err;
        CHECK_TRUE(v_cpu.load(p_f32.string(), err), "load f32 mmproj: " + err);
        CHECK_TRUE(v_gpu.load(p_f32.string(), err), "load gpu mmproj: " + err);
        CHECK_TRUE(v_f16.load(p_f16.string(), err), "load f16 patch mmproj: " + err);
        v_cpu.set_use_gpu(false);
        v_cpu.set_gpu_mode(VisionGpuMode::Off);
        v_gpu.set_use_gpu(true);
        v_gpu.set_gpu_mode(VisionGpuMode::Stream2Slot);
        v_f16.set_use_gpu(true);
        v_f16.set_gpu_mode(VisionGpuMode::Stream2Slot);

        VisionImageResult r_cpu, r_gpu, r_f16;
        VisionTrace t_cpu, t_gpu;
        CHECK_TRUE(v_cpu.encode_image_bytes_traced(bmp.data(), bmp.size(), r_cpu, &t_cpu, err), "cpu win encode: " + err);
        CHECK_TRUE(v_gpu.encode_image_bytes_traced(bmp.data(), bmp.size(), r_gpu, &t_gpu, err), "gpu win encode: " + err);
        CHECK_TRUE(v_f16.encode_image_bytes(bmp.data(), bmp.size(), r_f16, err), "f16 patch encode: " + err);

        CHECK_EQ(r_gpu.nx, gw / M, "windowed nx");
        CHECK_EQ(r_gpu.ny, gh / M, "windowed ny");
        CHECK_EQ(r_gpu.emb.size(), r_cpu.emb.size(), "windowed emb size");

        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < r_cpu.emb.size(); ++i) {
            const double a = r_cpu.emb[i], b = r_gpu.emb[i];
            dot += a * b; na += a * a; nb += b * b;
            max_abs = std::max(max_abs, std::fabs(a - b));
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        CHECK_TRUE(cos_sim > 0.999, "32x32 windowed GPU vs CPU cosine=" + std::to_string(cos_sim));
        CHECK_TRUE(max_abs < 0.05, "32x32 windowed GPU vs CPU max_abs=" + std::to_string(max_abs));

        // Verify F16 patch embeddings match widened F32 bit-for-bit on the same GPU path.
        double f16_diff = 0.0;
        for (size_t i = 0; i < r_gpu.emb.size(); ++i) {
            f16_diff = std::max(f16_diff, std::fabs(static_cast<double>(r_gpu.emb[i]) - static_cast<double>(r_f16.emb[i])));
        }
        CHECK_TRUE(f16_diff < 1e-5, "F16 patch vs widened F32 max_diff=" + std::to_string(f16_diff));
        std::printf("[PASS] test_vision_cuda_fast_q8_window_and_f16_patch (Q8_0+Q4_K+32x32win cos=%.6f max_abs=%.2e f16_patch_diff=%.2e)\n",
                    cos_sim, max_abs, f16_diff);
    }
}

static void check_zero_ulp_bits(const std::vector<float>& ref, const std::vector<float>& got,
                                const std::string& label) {
    CHECK_EQ(ref.size(), got.size(), label + " size mismatch");
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &ref[i], sizeof(a));
        std::memcpy(&b, &got[i], sizeof(b));
        if (a != b) {
            std::ostringstream oss;
            oss << label << " bit mismatch at i=" << i
                << " ref=" << ref[i] << " got=" << got[i];
            throw TestFailure(oss.str());
        }
    }
}

static void test_q4k_gm_zero_ulp(const cudaDeviceProp& prop) {
    if (prop.major < 8) {
        std::printf("[SKIP] test_q4k_gm_zero_ulp (requires sm_80+)\n");
        return;
    }
    constexpr int K = 512, N = 256, T_max = 32;
    const int nb32 = K / 32;
    SplitMix64 rng(0x20261222ULL);
    std::vector<float> hx(static_cast<size_t>(T_max) * K);
    for (float& v : hx) v = rng.uniform(-1.0f, 1.0f);

    DeviceBuf<float> dx(hx.size());
    DeviceBuf<uint8_t> dq(static_cast<size_t>(T_max) * nb32 * sizeof(kern::Q81BlockRaw));
    dx.upload(hx);
    kern::k_quantize_q8_1<<<static_cast<unsigned>((hx.size() + 255) / 256), 256>>>(
        dx.ptr, reinterpret_cast<kern::Q81BlockRaw*>(dq.ptr), static_cast<int>(hx.size()));
    GLIMMER_CUDA_CHECK(cudaGetLastError());

    const size_t wbytes = static_cast<size_t>(N) * (K / 256) * 144u;
    std::vector<uint8_t> hw(wbytes);
    for (uint8_t& b : hw) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    for (size_t off = 0; off < wbytes; off += 144u) {
        const uint16_t d = 0x2C00u;   // 0.0625
        const uint16_t dm = 0x2800u;  // 0.03125
        std::memcpy(hw.data() + off, &d, 2);
        std::memcpy(hw.data() + off + 2, &dm, 2);
    }
    DeviceBuf<uint8_t> dw(wbytes);
    dw.upload(hw);
    DeviceBuf<float> y_ref(static_cast<size_t>(T_max) * N);
    DeviceBuf<float> y_got(static_cast<size_t>(T_max) * N);
    DeviceBuf<float> scratch(static_cast<size_t>(T_max) * N * 8u);
    for (int T : {4, 8, 12, 16, 24}) {
        for (int bm : {16, 32, 64}) {
            if (T > 16 && bm == 64) continue;
            y_ref.poison_nan(); y_got.poison_nan();
            CHECK_TRUE(strata::glimmer::tc16::launch_tc16_wide(12, dw.ptr, dq.ptr, y_ref.ptr, K, N, T, 0, bm, false),
                       "q4k wide baseline launch failed");
            CHECK_TRUE(strata::glimmer::tc16::launch_tc16_wide(12, dw.ptr, dq.ptr, y_got.ptr, K, N, T, 0, bm, true),
                       "q4k wide gm launch failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            auto ref_h = y_ref.download();
            auto got_h = y_got.download();
            ref_h.resize(static_cast<size_t>(T) * N);
            got_h.resize(static_cast<size_t>(T) * N);
            check_zero_ulp_bits(ref_h, got_h, "q4k_wide_gm T=" + std::to_string(T) + " bm=" + std::to_string(bm));
        }
        y_ref.poison_nan(); y_got.poison_nan();
        CHECK_TRUE(strata::glimmer::tc16::launch_tc16_q4k_splitk(dw.ptr, dq.ptr, y_ref.ptr, scratch.ptr, scratch.count, K, N, T, 0, 16, 4, false),
                   "q4k splitk baseline launch failed");
        CHECK_TRUE(strata::glimmer::tc16::launch_tc16_q4k_splitk(dw.ptr, dq.ptr, y_got.ptr, scratch.ptr, scratch.count, K, N, T, 0, 16, 4, true),
                   "q4k splitk gm launch failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        auto ref_h = y_ref.download();
        auto got_h = y_got.download();
        ref_h.resize(static_cast<size_t>(T) * N);
        got_h.resize(static_cast<size_t>(T) * N);
        check_zero_ulp_bits(ref_h, got_h, "q4k_splitk_gm T=" + std::to_string(T));
    }
    std::printf("[PASS] test_q4k_gm_zero_ulp (0-ULP bit-exact)\n");
}

static void check_obs_parity(const std::vector<float>& ref, const std::vector<float>& got,
                             double max_abs_lim, double rms_lim, double min_cos,
                             const std::string& label) {
    CHECK_EQ(ref.size(), got.size(), label + " size mismatch");
    check_all_finite(ref, (label + " ref").c_str());
    check_all_finite(got, (label + " got").c_str());
    double max_abs = 0.0, sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(got[i]);
        const double d = std::fabs(a - b);
        if (d > max_abs) max_abs = d;
        sq += d * d;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double rms = std::sqrt(sq / static_cast<double>(std::max<size_t>(1, ref.size())));
    const double cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    if (max_abs > max_abs_lim || rms > rms_lim || cos < min_cos) {
        std::ostringstream oss;
        oss << label << " parity fail: max_abs=" << max_abs << " (lim " << max_abs_lim
            << ") rms=" << rms << " (lim " << rms_lim << ") cos=" << cos << " (lim " << min_cos << ")";
        throw TestFailure(oss.str());
    }
}

static void test_kvq_tc_split_s1_parity(const cudaDeviceProp& prop) {
    if (prop.major < 8) {
        std::printf("[SKIP] test_kvq_tc_split_s1_parity (requires sm_80+)\n");
        return;
    }
    constexpr int n_head = 32, n_kv = 2, head_dim = 128, max_splits = 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
        kern::k_gqa_flash_tc_prefill_kvq_q8t_async<true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
        kern::k_gqa_flash_tc_prefill_kvq_q8t_async<false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
        kern::k_gqa_attention_kvq_tc_split_s1<true, 8, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
        kern::k_gqa_attention_kvq_tc_split_s1<false, 8, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    struct Case { int pos0; int sw_win; int kv_cap; int kv_rows; };
    const Case cases[] = {
        {37,   0,    0,    64},
        {2555, 2048, 4096, 4096},
        {2555, 2048, 2560, 2560},
        {2555, 2048, 2304, 2304},
    };
    SplitMix64 rng(0x5090cafeULL);
    std::vector<float> h_norm(head_dim, 1.0f);
    DeviceBuf<float> d_norm(head_dim);
    d_norm.upload(h_norm);

    for (int is_q5_i = 0; is_q5_i <= 1; ++is_q5_i) {
        const bool is_q5 = (is_q5_i != 0);
        const int stride = kern::kvq_stride(n_kv, head_dim, is_q5);
        for (const auto& c : cases) {
            const int kv_len = c.pos0 + 24;
            std::vector<float> h_k(static_cast<size_t>(kv_len) * n_kv * head_dim);
            std::vector<float> h_v(static_cast<size_t>(kv_len) * n_kv * head_dim);
            for (float& x : h_k) x = rng.uniform(-0.5f, 0.5f);
            for (float& x : h_v) x = rng.uniform(-0.5f, 0.5f);
            DeviceBuf<float> d_hk(h_k.size()), d_hv(h_v.size());
            d_hk.upload(h_k);
            d_hv.upload(h_v);
            const int zero = 0;
            DeviceBuf<int> d_pos0(1), d_pos(1);
            d_pos0.upload(&zero, 1);
            d_pos.upload(&c.pos0, 1);
            DeviceBuf<uint8_t> d_ck(static_cast<size_t>(c.kv_rows) * stride);
            DeviceBuf<uint8_t> d_cv(static_cast<size_t>(c.kv_rows) * stride);
            d_ck.zero();
            d_cv.zero();
            if (is_q5) {
                kern::k_qk_norm_rope_kvq<true><<<dim3(n_kv, kv_len), head_dim / 2>>>(
                    nullptr, d_hk.ptr, d_hv.ptr, d_norm.ptr, d_norm.ptr,
                    d_ck.ptr, d_cv.ptr, d_pos0.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, c.sw_win > 0, c.kv_cap);
            } else {
                kern::k_qk_norm_rope_kvq<false><<<dim3(n_kv, kv_len), head_dim / 2>>>(
                    nullptr, d_hk.ptr, d_hv.ptr, d_norm.ptr, d_norm.ptr,
                    d_ck.ptr, d_cv.ptr, d_pos0.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, c.sw_win > 0, c.kv_cap);
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());

            for (int T : {4, 8, 12, 16}) {
                std::vector<float> h_q(static_cast<size_t>(T) * n_head * head_dim);
                for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);
                DeviceBuf<float> d_q(h_q.size());
                d_q.upload(h_q);
                const size_t n_ml = static_cast<size_t>(T) * n_head * max_splits;
                DeviceBuf<float> d_po(n_ml * head_dim), d_pm(n_ml), d_pl(n_ml);
                DeviceBuf<float> d_out_ref(static_cast<size_t>(T) * n_head * head_dim);
                DeviceBuf<float> d_out_tc(static_cast<size_t>(T) * n_head * head_dim);
                for (int splits : {1, 8, 16, 42}) {
                    d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_out_ref.poison_nan();
                    if (is_q5) {
                        kern::k_gqa_attention_kvq_split_s1<true, 2, false><<<dim3(n_kv, (T + 1) / 2, splits), 256>>>(
                            d_q.ptr, d_ck.ptr, d_cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                            d_pos.ptr, T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, splits);
                    } else {
                        kern::k_gqa_attention_kvq_split_s1<false, 2, false><<<dim3(n_kv, (T + 1) / 2, splits), 256>>>(
                            d_q.ptr, d_ck.ptr, d_cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                            d_pos.ptr, T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, splits);
                    }
                    kern::launch_gqa_split_reduce(
                        d_po.ptr, d_pm.ptr, d_pl.ptr, d_out_ref.ptr,
                        T, n_head, head_dim, splits, splits, nullptr);
                    GLIMMER_CUDA_CHECK(cudaGetLastError());

                    d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_out_tc.poison_nan();
                    if (is_q5) {
                        kern::k_gqa_attention_kvq_tc_split_s1<true, 8, false><<<dim3(n_kv, (T + 7) / 8, splits), 256>>>(
                            d_q.ptr, d_ck.ptr, d_cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                            d_pos.ptr, T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, splits);
                    } else {
                        kern::k_gqa_attention_kvq_tc_split_s1<false, 8, false><<<dim3(n_kv, (T + 7) / 8, splits), 256>>>(
                            d_q.ptr, d_ck.ptr, d_cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                            d_pos.ptr, T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, splits);
                    }
                    kern::launch_gqa_split_reduce(
                        d_po.ptr, d_pm.ptr, d_pl.ptr, d_out_tc.ptr,
                        T, n_head, head_dim, splits, splits, nullptr);
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

                    check_obs_parity(d_out_ref.download(), d_out_tc.download(), 5e-3, 1e-3, 0.99995,
                                     std::string("kvq_tc_split_s1 ") + (is_q5 ? "Q5_0" : "Q4_0") +
                                     " pos0=" + std::to_string(c.pos0) + " cap=" + std::to_string(c.kv_cap) +
                                     " T=" + std::to_string(T) + " sp=" + std::to_string(splits));
                }
            }

            constexpr int Tp = 24;
            std::vector<float> h_qp(static_cast<size_t>(Tp) * n_head * head_dim);
            for (float& x : h_qp) x = rng.uniform(-0.5f, 0.5f);
            DeviceBuf<float> d_qp(h_qp.size());
            d_qp.upload(h_qp);
            DeviceBuf<float> d_pref_ref(h_qp.size()), d_pref_got(h_qp.size());
            d_pref_ref.poison_nan(); d_pref_got.poison_nan();
            if (is_q5) {
                kern::k_gqa_flash_tc_prefill_kvq<true><<<dim3((Tp + 3) / 4, n_kv), 128>>>(
                    d_qp.ptr, d_ck.ptr, d_cv.ptr, d_pref_ref.ptr, d_pos.ptr,
                    Tp, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, scale);
                kern::k_gqa_flash_tc_prefill_kvq_q8t_async<true><<<dim3((Tp + 7) / 8, n_kv), 256>>>(
                    d_qp.ptr, d_ck.ptr, d_cv.ptr, d_pref_got.ptr, d_pos.ptr,
                    Tp, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, scale);
            } else {
                kern::k_gqa_flash_tc_prefill_kvq<false><<<dim3((Tp + 3) / 4, n_kv), 128>>>(
                    d_qp.ptr, d_ck.ptr, d_cv.ptr, d_pref_ref.ptr, d_pos.ptr,
                    Tp, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, scale);
                kern::k_gqa_flash_tc_prefill_kvq_q8t_async<false><<<dim3((Tp + 7) / 8, n_kv), 256>>>(
                    d_qp.ptr, d_ck.ptr, d_cv.ptr, d_pref_got.ptr, d_pos.ptr,
                    Tp, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, scale);
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            check_obs_parity(d_pref_ref.download(), d_pref_got.download(), 5e-3, 1e-3, 0.99995,
                             std::string("prefill_kvq_q8t_async ") + (is_q5 ? "Q5_0" : "Q4_0") +
                             " cap=" + std::to_string(c.kv_cap));
        }
    }
    std::printf("[PASS] test_kvq_tc_split_s1_parity (Q5_0/Q4_0 linear+pow2+compact SWA rings)\n");
}

static void test_batch_sync_consolidate_parity() {
    constexpr int B = 4, vocab = 256;
    SplitMix64 rng(0xba7c511cULL);
    std::vector<float> h_logits(static_cast<size_t>(B) * vocab);
    for (float& v : h_logits) v = rng.uniform(-5.0f, 5.0f);

    const float rep[B]  = {1.0f, 1.4f, 1.25f, 1.7f};
    const float freq[B] = {0.0f, 0.25f, 0.0f, 0.15f};
    const float pres[B] = {0.0f, 0.15f, 0.35f, 0.05f};

    std::vector<int32_t> h_rows, h_ids, h_cnts;
    for (int r = 0; r < B; ++r) {
        if (r == 0) continue; // inactive row
        for (int k = 0; k < 24; ++k) {
            const int32_t id = (r * 37 + k * 7) % vocab;
            h_rows.push_back(r);
            h_ids.push_back(id);
            h_cnts.push_back(1 + (k % 4));
        }
    }
    const int n_entries = static_cast<int>(h_ids.size());

    DeviceBuf<float> d_ref(h_logits.size()), d_got(h_logits.size());
    d_ref.upload(h_logits);
    d_got.upload(h_logits);
    DeviceBuf<int32_t> d_rows(n_entries), d_ids(n_entries), d_cnts(n_entries);
    d_rows.upload(h_rows);
    d_ids.upload(h_ids);
    d_cnts.upload(h_cnts);
    DeviceBuf<float> d_rep(B), d_freq(B), d_pres(B);
    d_rep.upload(rep, B);
    d_freq.upload(freq, B);
    d_pres.upload(pres, B);

    // Reference: per-row k_apply_penalties_sparse (matching upstream batch_step loop).
    int off = 0;
    for (int r = 0; r < B; ++r) {
        int cnt = 0;
        while (off + cnt < n_entries && h_rows[static_cast<size_t>(off + cnt)] == r) ++cnt;
        if (cnt > 0) {
            kern::k_apply_penalties_sparse<<<(cnt + 255) / 256, 256>>>(
                d_ref.ptr, vocab, d_rows.ptr + off, d_ids.ptr + off, d_cnts.ptr + off,
                cnt, rep[r], freq[r], pres[r]);
        }
        off += cnt;
    }

    // Batched: single k_apply_penalties_sparse_per_row launch across all rows.
    kern::k_apply_penalties_sparse_per_row<<<(n_entries + 255) / 256, 256>>>(
        d_got.ptr, vocab, d_rows.ptr, d_ids.ptr, d_cnts.ptr,
        n_entries, d_rep.ptr, d_freq.ptr, d_pres.ptr);
    GLIMMER_CUDA_CHECK(cudaGetLastError());
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

    check_zero_ulp_bits(d_ref.download(), d_got.download(), "batch_sync_consolidate per_row_penalties");
    std::printf("[PASS] test_batch_sync_consolidate_parity (0-ULP bit-exact)\n");
}

static void test_sm86_tiled_kernels(const cudaDeviceProp& prop) {
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        std::printf("[SKIP] test_sm86_tiled_kernels (requires SM75+)\n");
        return;
    }
    SplitMix64 rng(0x5A8671EDULL);
    constexpr int K = 512;
    constexpr int N = 64;

    std::vector<float> h_x_max(64 * K);
    for (float& v : h_x_max) v = rng.uniform(-1.0f, 1.0f);
    DeviceBuf<float> d_x_max(h_x_max.size());
    d_x_max.upload(h_x_max);
    DeviceBuf<kern::Q81BlockRaw> d_q8_max(64 * (K / 32));
    glimmer_quantize_q8_1(d_x_max.ptr, d_q8_max.ptr, K, 64, nullptr);
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_q8_all = d_q8_max.download();
    const auto h_xq_f32_all = cpu_dequant_q8_1_mat(h_q8_all, 64, K);

    DeviceBuf<float> d_y(64 * N);
    DeviceBuf<float> d_y2(64 * N);
    DeviceBuf<float> d_scratch(8 * 64 * N);
    DeviceBuf<__half> d_f16(N * K);
    DeviceBuf<__nv_bfloat16> d_bf16(N * K);
    DeviceBuf<int8_t> d_i8(N * K);
    DeviceBuf<float> d_sw(N);
    DeviceBuf<kern::Q81BlockRaw> d_ffn_q8(64 * (N / 32));

    // Part 1: All 5 zero-overhead in-place tiled formats (Q4_K, Q6_K, Q3_K, Q2_K, IQ4_XS)
    const int kInplaceQtypes[] = {12, 14, 11, 10, 23};
    for (int qt : kInplaceQtypes) {
        const int kind = tiled86::tiled_kind_for_qtype(qt);
        CHECK_TRUE(tiled86::is_inplace_tiled(kind), "tiled_kind_for_qtype invalid qt=" + std::to_string(qt));
        auto w_raw = make_valid_quant_bytes(qt, K, N, rng);
        if (qt == 23) {
            // Keep SwiGLU(g)*u within Q8_1 fp16 scale range (<= 65504*127)
            for (size_t off = 0; off < w_raw.size(); off += 136) {
                const __half hh = __float2half(rng.uniform(0.001f, 0.004f)); uint16_t hd; std::memcpy(&hd, &hh, 2);
                std::memcpy(w_raw.data() + off, &hd, 2);
            }
        }
        const auto w_f32 = cpu_dequant_mat_all(qt, w_raw, N, K);
        const size_t tbytes = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8) * tiled86::tiled_chunk_bytes(kind);
        CHECK_TRUE(tbytes == w_raw.size(), "tiled86 0-byte invariant violated qt=" + std::to_string(qt));

        DeviceBuf<uint8_t> d_raw(w_raw.size()), d_tiled(tbytes);
        d_raw.upload(w_raw);
        CHECK_TRUE(tiled86::launch_repack_to_tiled(kind, d_raw.ptr, d_tiled.ptr, K, N, nullptr),
                   "launch_repack_to_tiled failed qt=" + std::to_string(qt));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        // 1a. FP16 & BF16 coalesced dequant vs exact host dequant
        CHECK_TRUE(tiled86::launch_dequant_tiled_fp16(kind, d_tiled.ptr, d_f16.ptr, 0, N, K, nullptr),
                   "launch_dequant_tiled_fp16 failed qt=" + std::to_string(qt));
        CHECK_TRUE(tiled86::launch_dequant_tiled_bf16(kind, d_tiled.ptr, d_bf16.ptr, 0, N, K, nullptr),
                   "launch_dequant_tiled_bf16 failed qt=" + std::to_string(qt));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto h_f16 = d_f16.download();
        const auto h_bf16 = d_bf16.download();
        double max_f16 = 0.0, max_bf16 = 0.0;
        for (size_t i = 0; i < w_f32.size(); ++i) {
            max_f16  = std::max(max_f16,  std::fabs(static_cast<double>(__half2float(h_f16[i]))     - static_cast<double>(__half2float(__float2half(w_f32[i])))));
            max_bf16 = std::max(max_bf16, std::fabs(static_cast<double>(__bfloat162float(h_bf16[i])) - static_cast<double>(__bfloat162float(__float2bfloat16(w_f32[i])))));
        }
        CHECK_TRUE(max_f16 <= 1e-4 && max_bf16 <= 1e-4,
                   "tiled86 dequant mismatch qt=" + std::to_string(qt) +
                   " f16=" + std::to_string(max_f16) + " bf16=" + std::to_string(max_bf16));

        // 1b. Direct INT8 row-scale dequant for Q4_K
        if (kind == tiled86::kQ4K) {
            CHECK_TRUE(tiled86::launch_dequant_q4k_tiled_i8_rowscale(d_tiled.ptr, d_i8.ptr, d_sw.ptr, 0, N, K, nullptr),
                       "launch_dequant_q4k_tiled_i8_rowscale failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto h_i8 = d_i8.download();
            const auto h_sw = d_sw.download();
            double max_rel = 0.0;
            for (int r = 0; r < N; ++r) {
                float rmax = 1e-6f;
                for (int k = 0; k < K; ++k) rmax = std::max(rmax, std::fabs(w_f32[static_cast<size_t>(r) * K + k]));
                for (int k = 0; k < K; ++k) {
                    const float got = static_cast<float>(h_i8[static_cast<size_t>(r) * K + k]) * h_sw[r];
                    max_rel = std::max(max_rel, std::fabs(static_cast<double>(got - w_f32[static_cast<size_t>(r) * K + k])) / rmax);
                }
            }
            CHECK_TRUE(max_rel <= 0.015, "q4k tiled i8 rowscale mismatch max_rel=" + std::to_string(max_rel));
        }

        // 1b'. Direct INT8 row-scale dequant for Q6_K: bit-identical to the BF16 panel + k_bf16_to_i8_rowscale route
        // (each weight rounded to BF16 before the row maximum and the INT8 rounding).
        if (kind == tiled86::kQ6K) {
            CHECK_TRUE(tiled86::launch_dequant_q6k_tiled_i8_rowscale(d_tiled.ptr, d_i8.ptr, d_sw.ptr, 0, N, K, nullptr),
                       "launch_dequant_q6k_tiled_i8_rowscale failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto h_i8 = d_i8.download();
            const auto h_sw = d_sw.download();
            int bad = 0;
            for (int r = 0; r < N; ++r) {
                float m = 0.0f;
                for (int k = 0; k < K; ++k) m = std::max(m, std::fabs(__bfloat162float(h_bf16[static_cast<size_t>(r) * K + k])));
                const float inv = (m > 1e-12f) ? (127.0f / m) : 0.0f;
                if (h_sw[r] != ((m > 1e-12f) ? (m * (1.0f / 127.0f)) : 1.0f)) ++bad;
                for (int k = 0; k < K; ++k) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(__bfloat162float(h_bf16[static_cast<size_t>(r) * K + k]) * inv))));
                    if (h_i8[static_cast<size_t>(r) * K + k] != q) ++bad;
                }
            }
            CHECK_TRUE(bad == 0, "q6k tiled i8 rowscale differs from the BF16 route in " + std::to_string(bad) + " values");
        }

        // 1c. DP4A GEMV (T = 1, 3)
        for (int T : {1, 3}) {
            d_y.poison_nan();
            CHECK_TRUE(tiled86::launch_tiled_gemv(kind, d_tiled.ptr, d_q8_max.ptr, d_y.ptr, K, N, T, nullptr),
                       "launch_tiled_gemv failed qt=" + std::to_string(qt));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto y_full = d_y.download();
            std::vector<float> y_got(y_full.begin(), y_full.begin() + static_cast<size_t>(T) * N);
            check_all_finite(y_got, "tiled86_gemv");
            check_matmul_parity_rel(w_f32, h_xq_f32_all, y_got, T, N, K, 1e-3, 1e-4,
                                    "tiled86_gemv qt=" + std::to_string(qt) + " T=" + std::to_string(T));
        }

        // 1d. INT8 TC GEMM (T = 4, 8, 16, 32, 64)
        for (int T : {4, 8, 16, 32, 64}) {
            d_y.poison_nan();
            CHECK_TRUE(tiled86::launch_tiled_tc(kind, d_tiled.ptr, d_q8_max.ptr, d_y.ptr,
                                                d_scratch.ptr, d_scratch.count, K, N, T, nullptr),
                       "launch_tiled_tc failed qt=" + std::to_string(qt));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto y_full = d_y.download();
            std::vector<float> y_got(y_full.begin(), y_full.begin() + static_cast<size_t>(T) * N);
            check_all_finite(y_got, "tiled86_tc");
            check_matmul_parity_rel(w_f32, h_xq_f32_all, y_got, T, N, K, 1e-3, 1e-4,
                                    "tiled86_tc qt=" + std::to_string(qt) + " T=" + std::to_string(T));
        }

        // 1e. Fused Pair TC & Fused FFN Gate+Up+SwiGLU->Q8_1 (Q4K, Q3K, Q2K, IQ4XS)
        if (kind != tiled86::kQ6K) {
            auto wu_raw = make_valid_quant_bytes(qt, K, N, rng);
            if (qt == 23) {
                for (size_t off = 0; off < wu_raw.size(); off += 136) {
                    const __half hh = __float2half(rng.uniform(0.001f, 0.004f)); uint16_t hd; std::memcpy(&hd, &hh, 2);
                    std::memcpy(wu_raw.data() + off, &hd, 2);
                }
            }
            const auto wu_f32 = cpu_dequant_mat_all(qt, wu_raw, N, K);
            DeviceBuf<uint8_t> d_raw_u(wu_raw.size()), d_tiled_u(tbytes);
            d_raw_u.upload(wu_raw);
            CHECK_TRUE(tiled86::launch_repack_to_tiled(kind, d_raw_u.ptr, d_tiled_u.ptr, K, N, nullptr),
                       "launch_repack_to_tiled up failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            // Pair TC (T = 16)
            d_y.poison_nan(); d_y2.poison_nan();
            CHECK_TRUE(tiled86::launch_tiled_pair_tc(kind, d_tiled.ptr, d_y.ptr, N, d_tiled_u.ptr, d_y2.ptr, N,
                                                     d_q8_max.ptr, K, 16, nullptr),
                       "launch_tiled_pair_tc failed qt=" + std::to_string(qt));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            {
                const auto y0_full = d_y.download(), y1_full = d_y2.download();
                std::vector<float> y0(y0_full.begin(), y0_full.begin() + 16 * N);
                std::vector<float> y1(y1_full.begin(), y1_full.begin() + 16 * N);
                check_matmul_parity_rel(w_f32,  h_xq_f32_all, y0, 16, N, K, 1e-3, 1e-4, "tiled86_pair0 qt=" + std::to_string(qt));
                check_matmul_parity_rel(wu_f32, h_xq_f32_all, y1, 16, N, K, 1e-3, 1e-4, "tiled86_pair1 qt=" + std::to_string(qt));
            }

            // Fused FFN GU -> Q8_1 (T = 8, 16, 42)
            for (int T : {8, 16, 42}) {
                CHECK_TRUE(tiled86::launch_tiled_ffn_gu_tc(kind, d_tiled.ptr, d_tiled_u.ptr, d_q8_max.ptr, d_ffn_q8.ptr, K, N, T, nullptr),
                           "launch_tiled_ffn_gu_tc failed qt=" + std::to_string(qt));
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto got_q8 = d_ffn_q8.download();
                std::vector<kern::Q81BlockRaw> got_sub(got_q8.begin(), got_q8.begin() + static_cast<size_t>(T) * (N / 32));
                const auto got_f = cpu_dequant_q8_1_mat(got_sub, T, N);
                double max_abs = 0.0, ref_max = 1e-6;
                for (int t = 0; t < T; ++t) {
                    for (int n = 0; n < N; ++n) {
                        double g = 0.0, u = 0.0;
                        for (int k = 0; k < K; ++k) {
                            const double xv = static_cast<double>(h_xq_f32_all[static_cast<size_t>(t) * K + k]);
                            g += static_cast<double>(w_f32[static_cast<size_t>(n) * K + k]) * xv;
                            u += static_cast<double>(wu_f32[static_cast<size_t>(n) * K + k]) * xv;
                        }
                        const double ref = (g / (1.0 + std::exp(-g))) * u;
                        ref_max = std::max(ref_max, std::fabs(ref));
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got_f[static_cast<size_t>(t) * N + n]) - ref));
                    }
                }
                CHECK_TRUE(max_abs <= 0.03 * ref_max + 1e-3,
                           "tiled86_ffn_gu_tc mismatch qt=" + std::to_string(qt) + " T=" + std::to_string(T) +
                           " max_abs=" + std::to_string(max_abs) + " ref_max=" + std::to_string(ref_max));
            }
            if (kind == tiled86::kQ4K) {
                // Q4_K T=1..3 fused FFN GU GEMV (both F32 and Q8_1) + multi GEMV
                CHECK_TRUE(tiled86::launch_q4k_tiled_ffn_gu_gemv(d_tiled.ptr, d_tiled_u.ptr, d_q8_max.ptr, d_y.ptr, d_ffn_q8.ptr, K, N, 2, true, nullptr),
                           "launch_q4k_tiled_ffn_gu_gemv q8 failed");
                CHECK_TRUE(tiled86::launch_q4k_tiled_multi_gemv(d_tiled.ptr, d_y.ptr, N, d_tiled_u.ptr, d_y2.ptr, N,
                                                                nullptr, nullptr, 0, nullptr, nullptr, 0, d_q8_max.ptr, K, 2, nullptr),
                           "launch_q4k_tiled_multi_gemv failed");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto y0_full = d_y.download(), y1_full = d_y2.download();
                std::vector<float> y0(y0_full.begin(), y0_full.begin() + 2 * N);
                std::vector<float> y1(y1_full.begin(), y1_full.begin() + 2 * N);
                check_matmul_parity_rel(w_f32,  h_xq_f32_all, y0, 2, N, K, 1e-3, 1e-4, "q4k_multi_gemv0");
                check_matmul_parity_rel(wu_f32, h_xq_f32_all, y1, 2, N, K, 1e-3, 1e-4, "q4k_multi_gemv1");
            }
        }
    }

    // Part 2: All 7 IQ* formats via R4TiledChunk (all 6 R4 modes 0..5!)
    const int kIqTypes[] = {16, 17, 18, 19, 21, 22, 29};
    for (int qt : kIqTypes) {
        const int mode = r4::repack_mode_for_qtype(qt);
        const auto w_raw = make_valid_quant_bytes(qt, K, N, rng);
        const auto w_f32 = cpu_dequant_mat_all(qt, w_raw, N, K);
        DeviceBuf<uint8_t> d_raw(w_raw.size()), d_r4(r4::repack_r4_bytes(K, N));
        const size_t r4t_bytes = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8) * sizeof(tiled86::R4TiledChunk);
        DeviceBuf<uint8_t> d_r4t(r4t_bytes);
        d_raw.upload(w_raw);
        CHECK_TRUE(r4::launch_repack_iq_to_r4(qt, d_raw.ptr, d_r4.ptr, K, N, nullptr), "r4 repack failed");
        CHECK_TRUE(tiled86::launch_repack_r4_to_r4tiled(d_r4.ptr, d_r4t.ptr, K, N, nullptr), "r4t repack failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        // 2a. FP16 & BF16 dequant
        CHECK_TRUE(tiled86::launch_dequant_r4_tiled_fp16(mode, d_r4t.ptr, d_f16.ptr, 0, N, K, nullptr), "r4t deq fp16 failed");
        CHECK_TRUE(tiled86::launch_dequant_r4_tiled_bf16(mode, d_r4t.ptr, d_bf16.ptr, 0, N, K, nullptr), "r4t deq bf16 failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto h_f16 = d_f16.download(); const auto h_bf16 = d_bf16.download();
        double max_f16 = 0.0, max_bf16 = 0.0;
        for (size_t i = 0; i < w_f32.size(); ++i) {
            max_f16  = std::max(max_f16,  std::fabs(static_cast<double>(__half2float(h_f16[i]))     - static_cast<double>(__half2float(__float2half(w_f32[i])))));
            max_bf16 = std::max(max_bf16, std::fabs(static_cast<double>(__bfloat162float(h_bf16[i])) - static_cast<double>(__bfloat162float(__float2bfloat16(w_f32[i])))));
        }
        CHECK_TRUE(max_f16 <= 1e-4 && max_bf16 <= 1e-4, "r4t dequant mismatch qt=" + std::to_string(qt));

        // 2b. T=1 GEMV + T=8,16,32 TC16 + Pair TC + Fused FFN GU
        for (int T : {1, 3}) {
            d_y.poison_nan();
            CHECK_TRUE(tiled86::launch_r4_tiled_gemv(mode, d_r4t.ptr, d_q8_max.ptr, d_y.ptr, K, N, T, nullptr), "r4t gemv failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto y_full = d_y.download();
            std::vector<float> y_got(y_full.begin(), y_full.begin() + static_cast<size_t>(T) * N);
            check_matmul_parity_rel(w_f32, h_xq_f32_all, y_got, T, N, K, 1e-3, 1e-4, "r4t_gemv qt=" + std::to_string(qt));
        }
        for (int T : {8, 16, 32}) {
            d_y.poison_nan();
            CHECK_TRUE(tiled86::launch_r4_tiled_tc(mode, d_r4t.ptr, d_q8_max.ptr, d_y.ptr, d_scratch.ptr, d_scratch.count, K, N, T, nullptr),
                       "r4t tc failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto y_full = d_y.download();
            std::vector<float> y_got(y_full.begin(), y_full.begin() + static_cast<size_t>(T) * N);
            check_matmul_parity_rel(w_f32, h_xq_f32_all, y_got, T, N, K, 1e-3, 1e-4, "r4t_tc qt=" + std::to_string(qt));
        }
        d_y.poison_nan(); d_y2.poison_nan();
        CHECK_TRUE(tiled86::launch_r4_tiled_pair_tc(mode, d_r4t.ptr, d_y.ptr, N, d_r4t.ptr, d_y2.ptr, N, d_q8_max.ptr, K, 16, nullptr), "r4t pair failed");
        CHECK_TRUE(tiled86::launch_r4_tiled_ffn_gu_tc(mode, d_r4t.ptr, d_r4t.ptr, d_q8_max.ptr, d_ffn_q8.ptr, K, N, 16, nullptr), "r4t ffn_gu failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto y0_full = d_y.download(), y1_full = d_y2.download();
        std::vector<float> y0(y0_full.begin(), y0_full.begin() + 16 * N);
        std::vector<float> y1(y1_full.begin(), y1_full.begin() + 16 * N);
        check_matmul_parity_rel(w_f32, h_xq_f32_all, y0, 16, N, K, 1e-3, 1e-4, "r4t_pair0 qt=" + std::to_string(qt));
        check_matmul_parity_rel(w_f32, h_xq_f32_all, y1, 16, N, K, 1e-3, 1e-4, "r4t_pair1 qt=" + std::to_string(qt));
    }

    // Part 3: Split-K path check (K = 12288 >= 48*256 triggers sk=4 Split-K!)
    {
        constexpr int K_SK = 12288, N_SK = 64, T_SK = 16;
        std::vector<float> h_xk(T_SK * K_SK);
        for (float& v : h_xk) v = rng.uniform(-0.5f, 0.5f);
        DeviceBuf<float> d_xk(h_xk.size()); d_xk.upload(h_xk);
        DeviceBuf<kern::Q81BlockRaw> d_q8k(T_SK * (K_SK / 32));
        glimmer_quantize_q8_1(d_xk.ptr, d_q8k.ptr, K_SK, T_SK, nullptr);
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto h_xkf = cpu_dequant_q8_1_mat(d_q8k.download(), T_SK, K_SK);

        for (int qt : {12, 14, 11, 23}) {
            const int kind = tiled86::tiled_kind_for_qtype(qt);
            const auto w_raw = make_valid_quant_bytes(qt, K_SK, N_SK, rng);
            const auto w_f32 = cpu_dequant_mat_all(qt, w_raw, N_SK, K_SK);
            DeviceBuf<uint8_t> d_raw(w_raw.size()), d_tiled(w_raw.size());
            d_raw.upload(w_raw);
            CHECK_TRUE(tiled86::launch_repack_to_tiled(kind, d_raw.ptr, d_tiled.ptr, K_SK, N_SK, nullptr), "sk repack failed");
            d_y.poison_nan();
            CHECK_TRUE(tiled86::launch_tiled_tc(kind, d_tiled.ptr, d_q8k.ptr, d_y.ptr, d_scratch.ptr, d_scratch.count, K_SK, N_SK, T_SK, nullptr),
                       "sk tc failed qt=" + std::to_string(qt));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto y_full = d_y.download();
            std::vector<float> y_got(y_full.begin(), y_full.begin() + T_SK * N_SK);
            check_matmul_parity_rel(w_f32, h_xkf, y_got, T_SK, N_SK, K_SK, 1e-3, 1e-4, "tiled86_sk4 qt=" + std::to_string(qt));
        }
    }
    // Part 4: Heterogeneous R4Tiled Pair TC (IQ2_XS + IQ3_S) and Hetero FFN GU (IQ3_XXS + IQ3_S)
    {
        auto make_r4t = [&](int qt) {
            const auto wr = make_valid_quant_bytes(qt, K, N, rng);
            const auto wf = cpu_dequant_mat_all(qt, wr, N, K);
            const size_t r4b = r4::repack_r4_bytes(K, N);
            const size_t r4tb = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8) * sizeof(tiled86::R4TiledChunk);
            DeviceBuf<uint8_t> d_raw(wr.size()), d_tmp(r4b), d_r4t(r4tb);
            d_raw.upload(wr);
            CHECK_TRUE(r4::launch_repack_iq_to_r4(qt, d_raw.ptr, d_tmp.ptr, K, N, nullptr), "hetero repack r4 failed");
            CHECK_TRUE(tiled86::launch_repack_r4_to_r4tiled(d_tmp.ptr, d_r4t.ptr, K, N, nullptr), "hetero repack r4t failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            return std::make_pair(std::move(d_r4t), wf);
        };
        auto [d_iq2xs, wf_iq2xs] = make_r4t(17); // R4_IQ2_16
        auto [d_iq3s,  wf_iq3s]  = make_r4t(21); // R4_IQ3S_32
        auto [d_iq3x,  wf_iq3x]  = make_r4t(18); // R4_IQ3XXS_32

        d_y.poison_nan(); d_y2.poison_nan();
        CHECK_TRUE(tiled86::launch_r4_tiled_hetero_pair_tc(
                       r4::repack_mode_for_qtype(17), d_iq2xs.ptr, d_y.ptr, N,
                       r4::repack_mode_for_qtype(21), d_iq3s.ptr,  d_y2.ptr, N,
                       d_q8_max.ptr, K, 16, nullptr),
                   "launch_r4_tiled_hetero_pair_tc failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        {
            const auto y0_f = d_y.download(), y1_f = d_y2.download();
            std::vector<float> y0(y0_f.begin(), y0_f.begin() + 16 * N);
            std::vector<float> y1(y1_f.begin(), y1_f.begin() + 16 * N);
            check_matmul_parity_rel(wf_iq2xs, h_xq_f32_all, y0, 16, N, K, 1e-3, 1e-4, "r4t_hetero_pair0");
            check_matmul_parity_rel(wf_iq3s,  h_xq_f32_all, y1, 16, N, K, 1e-3, 1e-4, "r4t_hetero_pair1");
        }

        CHECK_TRUE(tiled86::launch_r4_tiled_ffn_gu_hetero_tc(
                       r4::repack_mode_for_qtype(18), d_iq3x.ptr,
                       r4::repack_mode_for_qtype(21), d_iq3s.ptr,
                       d_q8_max.ptr, d_ffn_q8.ptr, K, N, 16, nullptr),
                   "launch_r4_tiled_ffn_gu_hetero_tc failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        {
            const auto got_q8 = d_ffn_q8.download();
            std::vector<kern::Q81BlockRaw> got_sub(got_q8.begin(), got_q8.begin() + static_cast<size_t>(16) * (N / 32));
            const auto got_f = cpu_dequant_q8_1_mat(got_sub, 16, N);
            double max_abs = 0.0, ref_max = 1e-6;
            for (int t = 0; t < 16; ++t) {
                for (int n = 0; n < N; ++n) {
                    double g = 0.0, u = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = static_cast<double>(h_xq_f32_all[static_cast<size_t>(t) * K + k]);
                        g += static_cast<double>(wf_iq3x[static_cast<size_t>(n) * K + k]) * xv;
                        u += static_cast<double>(wf_iq3s[static_cast<size_t>(n) * K + k]) * xv;
                    }
                    const double ref = (g / (1.0 + std::exp(-g))) * u;
                    ref_max = std::max(ref_max, std::fabs(ref));
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(got_f[static_cast<size_t>(t) * N + n]) - ref));
                }
            }
            CHECK_TRUE(max_abs <= 0.03 * ref_max + 1e-3, "r4t_hetero_ffn_gu mismatch");
        }
    }

    {
        // Q6_K INT8 rounding case: d = 1/1024, first sub-block scale 13, codes +31 and +16, all other weights zero.
        // The BF16 panel rounds 13*31/1024 = 403/1024 to 404/1024, so the row gives [127, 65] (66 without that rounding).
        const int K = 6656, N = 32;
        const size_t blk = 210, row_bytes = static_cast<size_t>(K / 256) * blk;
        std::vector<uint8_t> raw(static_cast<size_t>(N) * row_bytes, 0);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* q = raw.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * blk;
                std::memset(q + 128, 0xAA, 64);              // qh: high bits 2 -> code 32 -> weight 0
                for (int i = 0; i < 16; ++i) q[192 + i] = 1;  // scales
                const __half hd = __float2half(1.0f / 1024.0f);
                std::memcpy(q + 208, &hd, 2);
                if (b == 0) {
                    q[0] = 0x0F; q[128] = 0xAB; q[129] = 0xAB;  // weight 0: code 63 (+31), weight 1: code 48 (+16)
                    q[192] = 13;
                }
            }
        }
        DeviceBuf<uint8_t> d_raw(raw.size()), d_t(raw.size());
        DeviceBuf<__nv_bfloat16> d_b(static_cast<size_t>(N) * K);
        DeviceBuf<int8_t> d_q(static_cast<size_t>(N) * K);
        DeviceBuf<float> d_s(static_cast<size_t>(N));
        d_raw.upload(raw);
        CHECK_TRUE(tiled86::launch_repack_to_tiled(tiled86::kQ6K, d_raw.ptr, d_t.ptr, K, N, nullptr), "q6k case repack failed");
        for (int row0 : {0, 16}) {
            const int tn = row0 ? 12 : 16;   // a full tile, then a 12-row tail
            GLIMMER_CUDA_CHECK(cudaMemset(d_q.ptr, 0x55, static_cast<size_t>(N) * K));   // poison: a launch that writes nothing fails
            GLIMMER_CUDA_CHECK(cudaMemset(d_s.ptr, 0x55, static_cast<size_t>(N) * sizeof(float)));
            CHECK_TRUE(tiled86::launch_dequant_q6k_tiled_i8_rowscale(d_t.ptr, d_q.ptr, d_s.ptr, row0, tn, K, nullptr),
                       "q6k case i8 failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto h_q = d_q.download();
            const auto h_s = d_s.download();
            const float want_s = (404.0f / 1024.0f) * (1.0f / 127.0f);
            bool ok = true;
            for (int r = 0; r < tn; ++r) {
                const int8_t* row = h_q.data() + static_cast<size_t>(r) * K;
                ok = ok && row[0] == 127 && row[1] == 65 && h_s[r] == want_s;
                for (int k = 2; k < K && ok; ++k) ok = row[k] == 0;
            }
            CHECK_TRUE(ok, "q6k i8 rounding case (row0=" + std::to_string(row0) + ") expected [127, 65]");
            // dst is tile-relative (row r of the launch lands at row r); rows past a short tail must stay untouched.
            bool tail_ok = true;
            float poison_s;
            std::memset(&poison_s, 0x55, sizeof poison_s);
            for (int r = tn; r < 16; ++r) {
                std::memcmp(&h_s[r], &poison_s, sizeof poison_s) == 0 || (tail_ok = false);
                for (int k = 0; k < K && tail_ok; ++k) tail_ok = static_cast<uint8_t>(h_q[static_cast<size_t>(r) * K + k]) == 0x55;
            }
            CHECK_TRUE(tail_ok, "q6k i8 tail (row0=" + std::to_string(row0) + ") wrote past its rows");
        }
    }
    std::printf("[PASS] test_sm86_tiled_kernels (Q4_K/Q6_K/Q3_K/Q2_K/IQ4_XS + all 7 IQ*->R4Tiled + Hetero Pair/FFN + FP16/BF16/INT8)\n");
}

// Segmented global KV prefill (stage + attend per key segment) must reproduce the single-shot path bit for bit.
static void test_segmented_kv_prefill(const cudaDeviceProp& prop) {
    if (!fatc::available(prop.major, prop.minor)) {
        std::printf("[SKIP] test_segmented_kv_prefill requires sm_75+\n");
        return;
    }
    constexpr int NH = 32, NKV = 2, D = 128;
    std::mt19937 rng(20260u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const int fmt : {fatc::kKvNvFp4, fatc::kKvQ8_0}) {
        const std::pair<int, int> cases[] = {{3000, 200}, {1900, 1024}, {4032, 64 + 1}, {0, 1500}};
        for (const auto& [pos0, T] : cases) {
            const int total = pos0 + T;
            const size_t stride = static_cast<size_t>(
                fmt == fatc::kKvNvFp4 ? fatc::detail::kv_nvfp4_stride(NKV) : fatc::detail::kv8_stride(NKV));
            std::vector<uint8_t> hk(stride * total), hv(stride * total);
            for (int t = 0; t < total; ++t) {
                for (auto* row : {hk.data() + stride * t, hv.data() + stride * t}) {
                    for (size_t i = 0; i < stride; ++i) row[i] = static_cast<uint8_t>(rng());
                    if (fmt == fatc::kKvNvFp4) {
                        for (size_t i = 0; i < stride; i += 9) row[i] = static_cast<uint8_t>(0x30 + rng() % 12);
                    } else {
                        for (size_t i = 0; i < 8; ++i) {
                            const uint16_t h = static_cast<uint16_t>(0x2000 + rng() % 512);
                            std::memcpy(row + NKV * D + 2 * i, &h, 2);
                        }
                    }
                }
            }
            std::vector<float> hq(static_cast<size_t>(T) * NH * D);
            for (float& x : hq) x = nd(rng);
            DeviceBuf<uint8_t> dk(hk.size()), dv(hv.size());
            DeviceBuf<float> dq(hq.size()), ref(hq.size()), out(hq.size()), st(static_cast<size_t>(T) * NH * 2);
            DeviceBuf<__half> sk(static_cast<size_t>(total) * NKV * D), sv(static_cast<size_t>(total) * NKV * D);
            DeviceBuf<int> dpos(1);
            dk.upload(hk); dv.upload(hv); dq.upload(hq); dpos.upload(std::vector<int>{pos0});
            ref.poison_nan();
            const float scale = 1.0f / std::sqrt(static_cast<float>(D));
            CHECK_TRUE(fatc::launch_stage_kv_to_fp16(fmt, dk.ptr, dv.ptr, sk.ptr, sv.ptr, dpos.ptr, total, T, NKV, nullptr) &&
                       fatc::launch_flash_prefill_gqa16_tc(fatc::kKvFp16, dq.ptr, sk.ptr, sv.ptr, ref.ptr, dpos.ptr, T,
                                                           NH, NKV, D, 0, total, scale, prop.major, nullptr, 0, prop.minor),
                       "single-shot staged prefill failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto want = ref.download();
            check_all_finite(want, "single-shot staged prefill");
            for (const int seg : {64, 1024, 2048, 8192}) {
                out.poison_nan(); st.poison_nan();
                for (int s0 = 0; s0 < total; s0 += seg) {
                    const int s1 = std::min(total, s0 + seg);
                    CHECK_TRUE(fatc::launch_stage_kv_to_fp16(fmt, dk.ptr, dv.ptr, sk.ptr, sv.ptr, dpos.ptr, s1 - s0, T,
                                                             NKV, nullptr, s0) &&
                               fatc::launch_flash_prefill_gqa16_seg(dq.ptr, sk.ptr, sv.ptr, out.ptr, st.ptr,
                                                                    st.ptr + static_cast<size_t>(T) * NH, dpos.ptr, T,
                                                                    NH, NKV, D, s0, s1, s1 == total, scale, nullptr),
                               "segmented prefill launch failed");
                }
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto got = out.download();
                CHECK_TRUE(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0,
                           "segmented prefill differs from single-shot: fmt=" + std::to_string(fmt) + " pos0=" +
                               std::to_string(pos0) + " T=" + std::to_string(T) + " seg=" + std::to_string(seg));
            }
        }
    }
    std::printf("[PASS] test_segmented_kv_prefill (NVFP4, Q8_0; bit-exact)\n");
}

// Zero-copy GPU token_embd gather must reproduce the host dequantizer for every superblock qtype.
static void test_gather_embed_superblock() {
    constexpr int V = 64, H = 1024;
    const std::vector<int32_t> h_ids = {3, 17, 63, 0, -1, V, 40, 5};
    const int T = static_cast<int>(h_ids.size());
    SplitMix64 rng(0xE3BEDULL);
    for (int qt : {10, 12, 14, 18}) {
        CHECK_TRUE(embed_qtype_gpu_supported(qt, H) && !embed_qtype_gpu_supported(qt, H + 32),
                   "embed_qtype_gpu_supported wrong for qtype " + std::to_string(qt));
        const auto raw = make_valid_quant_bytes(qt, H, V, rng);
        CHECK_TRUE(raw.size() == static_cast<size_t>(V) * (H / 256) * embed_superblock_bytes(qt),
                   "embed_superblock_bytes mismatch for qtype " + std::to_string(qt));
        const auto ref = cpu_dequant_mat_all(qt, raw, V, H);
        DeviceBuf<uint8_t> d_emb(raw.size());
        d_emb.upload(raw);
        DeviceBuf<int32_t> d_ids(T);
        d_ids.upload(h_ids);
        DeviceBuf<float> d_out(static_cast<size_t>(T) * H);
        for (bool do_rms : {false, true}) {
            d_out.poison_nan();
            launch_gather_embed_any_f32(d_emb.ptr, qt, d_ids.ptr, d_out.ptr, T, H, V, nullptr, do_rms, 1e-5f);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto got = d_out.download();
            for (int t = 0; t < T; ++t) {
                const int id = (h_ids[t] < 0 || h_ids[t] >= V) ? 0 : h_ids[t];
                std::vector<float> want(ref.begin() + static_cast<size_t>(id) * H,
                                        ref.begin() + static_cast<size_t>(id + 1) * H);
                if (do_rms) { // same arithmetic as GlimmerModel::dequant_embeddings_to_f32
                    double ss = 0.0;
                    for (float x : want) ss += static_cast<double>(x) * x;
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + 1e-5f);
                    for (float& x : want) x *= inv;
                }
                const float* g = got.data() + static_cast<size_t>(t) * H;
                if (qt != 12) { // Q4_K contracts with FMA, so it is only checked to tolerance below
                    const int diffs = count_diffs_bits(g, want.data(), H);
                    CHECK_TRUE(diffs == 0, "embed gather qtype " + std::to_string(qt) + " not bit-exact: " +
                                               std::to_string(diffs) + " diffs");
                }
                float peak = 0.0f;
                for (float x : want) peak = std::max(peak, std::fabs(x));
                for (int c = 0; c < H; ++c) {
                    CHECK_TRUE(std::fabs(g[c] - want[c]) <= 1e-5f * peak,
                               "embed gather mismatch for qtype " + std::to_string(qt));
                }
            }
        }
    }
    std::printf("[PASS] test_gather_embed_superblock (Q2_K, Q4_K, Q6_K, IQ3_XXS)\n");
}

static void test_sm120_wave2_tasks(const cudaDeviceProp& prop) {
    if (prop.major != 12 || prop.minor != 0) {
        std::printf("[SKIP] test_sm120_wave2_tasks (requires sm_120 Blackwell, got sm_%d%d)\n",
                    prop.major, prop.minor);
        return;
    }
    SplitMix64 rng(0x120A55AAULL);

    // 1. Task 22 (v2 table adapters) + Task 18c (launch_gqa128_fp16 opt-in head-major FP16 KV parity vs FP64 CPU ref).
    sm120w2::Context ctx;
    CHECK_TRUE(ctx.init(0, 16, 6656, 19968), "sm120w2::Context::init on sm_120");
    CHECK_TRUE(!ctx.has(sm120w2::kGqa128Fp16), "kGqa128Fp16 must stay opt-in (excluded from default mask 0x010a)");
    CHECK_TRUE(ctx.init(0, 16, 6656, 19968, sm120w2::kDefaultFeatureMask | sm120w2::kGqa128Fp16),
               "sm120w2::Context::init with explicit kGqa128Fp16 opt-in");
    CHECK_TRUE(ctx.has(sm120w2::kGqa128Fp16), "kGqa128Fp16 must activate when explicitly requested");
    {
        constexpr int n_head = 32;
        constexpr int n_kv = 2;
        constexpr int D = 128;
        constexpr int cap = 512;
        constexpr int pos0 = 250;
        constexpr int M = 4;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float> h_q(M * n_head * D);
        std::vector<__half> h_k_hm(n_kv * cap * D, __float2half(0.0f));
        std::vector<__half> h_v_hm(n_kv * cap * D, __float2half(0.0f));
        for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);
        for (int kh = 0; kh < n_kv; ++kh) {
            for (int t = 0; t < pos0 + M; ++t) {
                for (int d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(kh) * cap + t) * D + d;
                    h_k_hm[idx] = __float2half_rn(rng.uniform(-0.4f, 0.4f));
                    h_v_hm[idx] = __float2half_rn(rng.uniform(-0.4f, 0.4f));
                }
            }
        }
        DeviceBuf<float> d_q(h_q.size()), d_out(h_q.size());
        DeviceBuf<__half> d_k(h_k_hm.size()), d_v(h_v_hm.size());
        DeviceBuf<int> d_slot(1);
        d_q.upload(h_q);
        d_k.upload(h_k_hm);
        d_v.upload(h_v_hm);
        d_slot.upload({pos0});
        d_out.poison_nan();

        CHECK_TRUE(ctx.launch_gqa128_fp16(
                       d_k.ptr, d_v.ptr, cap, 320, 0, d_slot.ptr,
                       M, n_head, n_kv, /*token_major=*/true,
                       d_q.ptr, scale, d_out.ptr, nullptr, false),
                   "launch_gqa128_fp16 must succeed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_out.download();
        check_all_finite(got, "launch_gqa128_fp16 output");

        double max_err = 0.0;
        const int ratio = n_head / n_kv;
        for (int m = 0; m < M; ++m) {
            const int end_k = pos0 + m + 1;
            for (int h = 0; h < n_head; ++h) {
                const int kh = h / ratio;
                const float* qr = h_q.data() + (static_cast<size_t>(m) * n_head + h) * D;
                std::vector<double> scores(end_k);
                double smax = -1e30;
                for (int t = 0; t < end_k; ++t) {
                    const __half* kr = h_k_hm.data() + (static_cast<size_t>(kh) * cap + t) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(__half2float(kr[d]));
                    scores[t] = dot * scale;
                    if (scores[t] > smax) smax = scores[t];
                }
                double denom = 0.0;
                for (int t = 0; t < end_k; ++t) {
                    scores[t] = std::exp(scores[t] - smax);
                    denom += scores[t];
                }
                for (int d = 0; d < D; ++d) {
                    double ref = 0.0;
                    for (int t = 0; t < end_k; ++t) {
                        const __half* vr = h_v_hm.data() + (static_cast<size_t>(kh) * cap + t) * D;
                        ref += (scores[t] / denom) * static_cast<double>(__half2float(vr[d]));
                    }
                    const double gv = static_cast<double>(got[(static_cast<size_t>(m) * n_head + h) * D + d]);
                    max_err = std::max(max_err, std::fabs(gv - ref));
                }
            }
        }
        CHECK_TRUE(max_err < 2e-3, "launch_gqa128_fp16 max_err=" + std::to_string(max_err));
        std::printf("[PASS] test_sm120_wave2_gqa128_fp16 (max_err=%.2e, v2_hits=%llu)\n",
                    max_err, static_cast<unsigned long long>(ctx.v2_table_hits()));
    }

    // 2. Task 20: TpAllReduceChannel for D = 6656 (Muse-Glimmer n_embd, [2*M, 3328] single-launch packing!).
    {
        int dev_count = 0;
        GLIMMER_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        int dev1 = 0;
        if (dev_count >= 2) {
            cudaDeviceProp p1{};
            if (cudaGetDeviceProperties(&p1, 1) == cudaSuccess && p1.major == 12 && p1.minor == 0) dev1 = 1;
        }
        sm120w2::TpAllReduceChannel ar;
        CHECK_TRUE(ar.init(0, dev1, 64), "TpAllReduceChannel::init");
        constexpr int M = 4;
        constexpr int D = 6656;
        std::vector<float> h0(M * D), h1(M * D), out0(M * D), out1(M * D);
        for (size_t i = 0; i < h0.size(); ++i) {
            h0[i] = rng.uniform(-2.0f, 2.0f);
            h1[i] = rng.uniform(-2.0f, 2.0f);
        }
        float *d0 = nullptr, *d1 = nullptr;
        cudaStream_t s0 = nullptr, s1 = nullptr;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d0, h0.size() * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d0, h0.data(), h0.size() * sizeof(float), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev1));
        GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d1, h1.size() * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d1, h1.data(), h1.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK_TRUE(ar.allreduce_f32_pair(d0, d1, M, D, s0, s1, false), "TpAllReduceChannel::allreduce_f32_pair");
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(s0));
        GLIMMER_CUDA_CHECK(cudaMemcpy(out0.data(), d0, out0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev1));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(s1));
        GLIMMER_CUDA_CHECK(cudaMemcpy(out1.data(), d1, out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_TRUE(ar.check_ok(), "TpAllReduceChannel status must be kOk");

        for (size_t i = 0; i < h0.size(); ++i) {
            const float ref = h0[i] + h1[i];
            CHECK_TRUE(out0[i] == ref && out1[i] == ref, "TpAllReduceChannel D=6656 must be bit-exact p0 + p1");
        }
        cudaSetDevice(0); cudaFree(d0); cudaStreamDestroy(s0);
        cudaSetDevice(dev1); cudaFree(d1); cudaStreamDestroy(s1);
        cudaSetDevice(0);
        std::printf("[PASS] test_sm120_wave2_tp_allreduce (dev0=0 dev1=%d transport=%s D=6656 bit-exact)\n",
                    dev1, ar.transport_name());
    }
}

// #12072: NVFP4 (qtype=40) with large raw E4M3 block scales (e.g. 0x78 -> raw weight 1536) and small
// tensor_scale (1/16384) must NEVER overflow FP16-16F on sm_86 or saturate E4M3 FP8 on sm_89 during prefill.
static void test_nvfp4_prefill_range_parity(const TempDir& tmp, const cudaDeviceProp& prop) {
    constexpr int K = 256;
    constexpr int N = 64;
    constexpr float kTensorScale = 1.0f / 16384.0f;
    // Build a minimal real engine workspace so project_inner exercises the exact live arch prefill dispatch.
    const auto target_path = tmp.path / "target_nvfp4_range.gguf";
    write_synthetic_target_gguf(target_path, SynthTargetSpec{});
    GlimmerEngine eng(target_path.string(), "", 1, 256, KvMode::Fp16);
    auto& impl = *eng.impl_;
    auto& w = impl.ws[0];
    GLIMMER_CUDA_CHECK(cudaSetDevice(0));

    // Construct raw NVFP4 blocks (36 B per 64 elements): 4x UE4M3 scale bytes = 0x78 (256.0f),
    // alternating nibbles 0x7 (+6.0 -> raw +1536) and 0xF (-6.0 -> raw -1536) so any FP16-16F or E4M3 path overflows!
    const int nb_per_row = K / 64;
    std::vector<uint8_t> raw(static_cast<size_t>(N) * nb_per_row * 36u, 0u);
    std::vector<float> w_ref(static_cast<size_t>(N) * K, 0.0f);
    // Exact E2M1 nibble values for 0..15 (matching nvfp4_ue4m3_half_dev * c_kvalues_mxfp4x2):
    // scale byte 0x78 = exp 15, mant 0 -> 2^(15-7) = 256.0; nibble 7 = +6.0 -> +1536.0; nibble 15 = -6.0 -> -1536.0.
    // Use biased positive majority so dot product across K=256 easily exceeds FP16_MAX (65504) before tensor_scale!
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb_per_row; ++b) {
            uint8_t* blk = raw.data() + (static_cast<size_t>(r) * nb_per_row + b) * 36u;
            for (int s = 0; s < 4; ++s) blk[s] = 0x78u; // scale = 256.0
            for (int s = 0; s < 4; ++s) {
                for (int j = 0; j < 8; ++j) {
                    const bool neg0 = ((r + s + j) % 7 == 0);
                    const bool neg1 = ((r + s + j) % 5 == 0);
                    const uint8_t n0 = neg0 ? 0xFu : 0x7u;
                    const uint8_t n1 = neg1 ? 0xFu : 0x7u;
                    blk[4 + s * 8 + j] = static_cast<uint8_t>(n0 | (n1 << 4));
                    const int col0 = b * 64 + s * 16 + j;
                    const int col1 = col0 + 8;
                    w_ref[static_cast<size_t>(r) * K + col0] = (neg0 ? -1536.0f : 1536.0f) * kTensorScale;
                    w_ref[static_cast<size_t>(r) * K + col1] = (neg1 ? -1536.0f : 1536.0f) * kTensorScale;
                }
            }
        }
    }
    DeviceBuf<uint8_t> d_w(raw.size());
    d_w.upload(raw);
    GpuMatrix m_nvfp4{};
    m_nvfp4.d_ptr = d_w.ptr;
    m_nvfp4.bytes = raw.size();
    m_nvfp4.n_in = K;
    m_nvfp4.n_out = N;
    m_nvfp4.qtype = 40;
    m_nvfp4.nvfp4_scale = kTensorScale;
    m_nvfp4.owns_mem = false;

    SplitMix64 rng(0x12072CAFEULL);
    for (int T : {1, 16, 32, 128}) {
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (float& v : h_x) v = rng.uniform(0.5f, 1.5f); // strictly positive so dot product sums to ~250k before scale!
        DeviceBuf<float> d_x(h_x.size());
        DeviceBuf<float> d_y(static_cast<size_t>(T) * N);
        d_x.upload(h_x);
        d_y.poison_nan();
        w.q8_1_valid = false;
        w.x_f16_fmt = ActBufFormat::Invalid;
        impl.project_inner(w, m_nvfp4, d_x.ptr, d_y.ptr, T, false);
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        const auto got = d_y.download();
        const std::string lbl = "NVFP4 range parity T=" + std::to_string(T);
        check_all_finite(got, lbl.c_str());
        // True dot products are ~18.0; allow E2M1 activation quant (~1-2% rel_rms on sm_120 cuBLASLt)
        // while strictly catching sm_86 FP16-16F overflow (Inf/NaN or ~75% drop) and sm_89 E4M3 clamp (~80% drop).
        check_matmul_parity(w_ref, h_x, got, T, N, K, 1.5, 0.05, lbl.c_str());
    }
    std::printf("[PASS] test_nvfp4_prefill_range_parity (#12072, sm_%d%d, T=1/16/32/128)\n",
                prop.major, prop.minor);
}

static void test_vmm_buffer_rounding() {
    VmmBuffer vb;
    // gran == 0 guard
    CHECK_EQ(vb.rounded_bytes(1234), static_cast<size_t>(0), "gran=0 rounded_bytes");
    CHECK_EQ(vb.growth_bytes(1234), static_cast<size_t>(0), "gran=0 growth_bytes");

    const size_t g = 2ull << 20;
    vb.gran = g;
    vb.mapped_bytes = 0;
    CHECK_EQ(vb.rounded_bytes(0), static_cast<size_t>(0), "0 bytes");
    CHECK_EQ(vb.rounded_bytes(1), g, "1 byte rounds to gran");
    CHECK_EQ(vb.rounded_bytes(g - 1), g, "gran-1 rounds to gran");
    CHECK_EQ(vb.rounded_bytes(g), g, "gran stays gran");
    CHECK_EQ(vb.rounded_bytes(g + 1), 2 * g, "gran+1 rounds to 2*gran");
    CHECK_EQ(vb.growth_bytes(g + 1), 2 * g, "unmapped gran+1 needs 2*gran");

    // Overflow guard
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t max_aligned = (max_sz / g) * g;
    CHECK_EQ(vb.rounded_bytes(max_aligned), max_aligned, "max aligned exact");
    CHECK_EQ(vb.rounded_bytes(max_aligned + 1), static_cast<size_t>(0), "max_aligned+1 overflow returns 0");
    CHECK_EQ(vb.rounded_bytes(max_sz), static_cast<size_t>(0), "SIZE_MAX overflow returns 0");

    vb.mapped_bytes = g;
    CHECK_EQ(vb.growth_bytes(0), static_cast<size_t>(0), "mapped 0 needs 0");
    CHECK_EQ(vb.growth_bytes(g - 1), static_cast<size_t>(0), "already mapped gran-1");
    CHECK_EQ(vb.growth_bytes(g), static_cast<size_t>(0), "already mapped gran");
    CHECK_EQ(vb.growth_bytes(g + 1), g, "crossing gran boundary needs full gran");
    CHECK_EQ(vb.growth_bytes(2 * g), g, "exact 2*gran needs 1 gran");

    // Live GPU VMM allocation roundtrip
    VmmBuffer live;
    if (live.init(0, 4 * g, g)) {
        CHECK_TRUE(live.gran > 0, "live VMM gran > 0");
        const size_t lg = live.gran;
        CHECK_EQ(live.mapped_bytes, live.rounded_bytes(g), "initial mapped matches rounded");
        CHECK_TRUE(live.ensure_mapped(0), "live ensure_mapped(0) succeeds");
        CHECK_TRUE(!live.ensure_mapped(max_sz), "live ensure_mapped(SIZE_MAX) fails closed");
        CHECK_EQ(live.growth_bytes(live.mapped_bytes), static_cast<size_t>(0), "live already mapped");
        CHECK_EQ(live.growth_bytes(live.mapped_bytes + 1), lg, "live gran+1 predicts 1 granule");
        const size_t prev_mapped = live.mapped_bytes;
        CHECK_TRUE(live.ensure_mapped(prev_mapped + 1), "live ensure_mapped gran+1");
        CHECK_EQ(live.mapped_bytes - prev_mapped, lg, "actual physical growth matches growth_bytes");
        live.release();
    }
    std::printf("[PASS] test_vmm_buffer_rounding\n");
}

static void test_host_pool_physical_pinning() {
#if defined(__linux__)
    const auto phys = strata::glimmer::host_pool_detail::detect_physical_cpu_ids();
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool have_affinity = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    const int allowed_count = have_affinity ? CPU_COUNT(&allowed) : 0;

    if (!phys.empty()) {
        CHECK_EQ(strata::glimmer::host_pool_detail::detect_physical_cores(),
                 static_cast<int>(phys.size()),
                 "detect_physical_cores matches detect_physical_cpu_ids size");
        std::vector<std::tuple<int, int, int>> seen_cores;
        for (int cpu : phys) {
            CHECK_TRUE(cpu >= 0 && cpu < CPU_SETSIZE, "detected CPU in CPU_SETSIZE range");
            if (have_affinity) {
                CHECK_TRUE(CPU_ISSET(cpu, &allowed), "detected CPU is in sched_getaffinity mask");
            }
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
            std::ifstream fpkg(base + "/topology/physical_package_id");
            std::ifstream fcore(base + "/topology/core_id");
            int pkg = 0, cid = 0, die = 0;
            CHECK_TRUE(static_cast<bool>(fpkg >> pkg) && static_cast<bool>(fcore >> cid),
                       "sysfs topology readable for detected CPU");
            std::ifstream fdie(base + "/topology/die_id");
            if (fdie) {
                int parsed_die = 0;
                if (fdie >> parsed_die) die = parsed_die;
            }
            const auto key = std::make_tuple(pkg, die, cid);
            CHECK_TRUE(std::find(seen_cores.begin(), seen_cores.end(), key) == seen_cores.end(),
                       "detected physical CPU IDs must map to distinct physical cores");
            seen_cores.push_back(key);
        }

        if (phys.size() >= 2) {
            const int n = static_cast<int>(phys.size());
            std::vector<int> pinned_cpu(static_cast<size_t>(n), -1);
            std::vector<int> mask_count(static_cast<size_t>(n), -1);
            strata::glimmer::HostFfnPool pool(n, /*pin_threads=*/true);
            strata::glimmer::HostJobTag tag{};
            CHECK_TRUE(pool.dispatch(tag, [&](int wid, int /*nw*/) {
                if (wid == 0) return;
                cpu_set_t cur;
                CPU_ZERO(&cur);
                if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0) {
                    mask_count[static_cast<size_t>(wid)] = CPU_COUNT(&cur);
                    for (int c = 0; c < CPU_SETSIZE; ++c) {
                        if (CPU_ISSET(c, &cur)) {
                            pinned_cpu[static_cast<size_t>(wid)] = c;
                            break;
                        }
                    }
                }
            }), "HostFfnPool dispatch succeeds");
            for (int wid = 1; wid < n; ++wid) {
                CHECK_EQ(mask_count[static_cast<size_t>(wid)], 1, "worker pinned to single CPU");
                CHECK_EQ(pinned_cpu[static_cast<size_t>(wid)], phys[static_cast<size_t>(wid)],
                         "worker pinned to distinct physical core");
            }

            // Oversubscribed worker (worker_id >= phys.size()) must not wrap back onto phys[0].
            if (allowed_count > 1) {
                const int n_over = n + 1;
                int extra_mask_count = -1;
                int extra_first_cpu = -1;
                strata::glimmer::HostFfnPool over_pool(n_over, /*pin_threads=*/true);
                CHECK_TRUE(over_pool.dispatch(tag, [&](int wid, int /*nw*/) {
                    if (wid != n) return;
                    cpu_set_t cur;
                    CPU_ZERO(&cur);
                    if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0) {
                        extra_mask_count = CPU_COUNT(&cur);
                        for (int c = 0; c < CPU_SETSIZE; ++c) {
                            if (CPU_ISSET(c, &cur)) {
                                extra_first_cpu = c;
                                break;
                            }
                        }
                    }
                }), "oversubscribed HostFfnPool dispatch succeeds");
                CHECK_TRUE(!(extra_mask_count == 1 && extra_first_cpu == phys[0]),
                           "oversubscribed worker must not wrap onto phys_cpu_ids_[0]");
                CHECK_EQ(extra_mask_count, allowed_count,
                         "oversubscribed worker retains inherited affinity mask");
            }
        }
    }
    std::printf("[PASS] test_host_pool_physical_pinning (phys_cores=%zu)\n", phys.size());
#else
    strata::glimmer::HostFfnPool pool(2, /*pin_threads=*/true);
    int seen = 0;
    strata::glimmer::HostJobTag tag{};
    CHECK_TRUE(pool.dispatch(tag, [&](int wid, int /*nw*/) {
        if (wid == 0) seen = 1;
    }), "HostFfnPool dispatch succeeds");
    CHECK_EQ(seen, 1, "HostFfnPool caller ran");
    std::printf("[PASS] test_host_pool_physical_pinning (non-linux)\n");
#endif
}

static void test_bellman_selector_parity_and_optimality() {
    namespace kern = strata::glimmer::kernels;
    constexpr int V = 128;
    std::mt19937 rng(20261227u);
    std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
    std::uniform_real_distribution<float> sd(-2.0f, 2.0f);

    for (int rank : {256, 65}) {
        std::vector<__nv_bfloat16> h_pred(static_cast<size_t>(V) * rank);
        std::vector<__nv_bfloat16> h_succ(static_cast<size_t>(V) * rank);
        std::vector<uint16_t> h_pred_u16(static_cast<size_t>(V) * rank);
        std::vector<uint16_t> h_succ_u16(static_cast<size_t>(V) * rank);
        for (size_t i = 0; i < h_pred.size(); ++i) {
            h_pred[i] = __float2bfloat16(ud(rng));
            h_succ[i] = __float2bfloat16(ud(rng));
            std::memcpy(&h_pred_u16[i], &h_pred[i], 2);
            std::memcpy(&h_succ_u16[i], &h_succ[i], 2);
        }
        std::vector<float> h_gate(15u * rank);
        for (float& g : h_gate) g = ud(rng) * 2.0f;
        std::vector<kern::DraftCand> h_cand(15u * 16u);
        std::vector<uint8_t> h_cnt(15u, 16u);
        h_cnt[3] = 7u;
        h_cnt[11] = 10u;
        for (int r = 0; r < 15; ++r) {
            for (int c = 0; c < 16; ++c) {
                h_cand[static_cast<size_t>(r * 16 + c)] = {sd(rng), (r * 7 + c * 3) % V};
            }
        }
        const int32_t anchor = 17;

        __nv_bfloat16 *d_pred = nullptr, *d_succ = nullptr;
        kern::DraftCand* d_cand = nullptr;
        float *d_gate = nullptr, *d_q = nullptr, *d_surv = nullptr;
        int32_t *d_ids = nullptr, *d_anchor = nullptr;
        uint8_t* d_cnt = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * 2));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * 2));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_cand, h_cand.size() * sizeof(kern::DraftCand)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_q, 15u * 16u * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_surv, 16u * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_ids, 16u * sizeof(int32_t)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_anchor, sizeof(int32_t)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_cnt, 15u));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * 2, cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * 2, cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_cand, h_cand.data(), h_cand.size() * sizeof(kern::DraftCand), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), 15u, cudaMemcpyHostToDevice));

        for (bool vit : {false, true}) {
            const float tau = 1.75f;
            kern::launch_dflash_selector_bellman15(
                d_pred, d_succ, d_cand, d_gate, d_ids, d_q, d_surv,
                d_anchor, rank, V, tau, vit, d_cnt, 0);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> g_ids(16), c_ids(16);
            std::vector<float> g_q(15 * 16), c_q(15 * 16), g_surv(16), c_surv(16);
            GLIMMER_CUDA_CHECK(cudaMemcpy(g_ids.data(), d_ids, 16 * 4, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(g_q.data(), d_q, 15 * 16 * 4, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(g_surv.data(), d_surv, 16 * 4, cudaMemcpyDeviceToHost));

            cpu_dflash_selector_bellman15(
                h_pred_u16.data(), h_succ_u16.data(), h_cand.data(), h_gate.data(),
                c_ids.data(), c_q.data(), c_surv.data(), anchor, rank, V, tau, vit, h_cnt.data());

            for (int i = 0; i < 16; ++i) {
                CHECK_EQ(g_ids[i], c_ids[i], "Bellman GPU/CPU id mismatch at pos " + std::to_string(i));
                CHECK_TRUE(std::fabs(g_surv[i] - c_surv[i]) <= 1e-4f,
                           "Bellman GPU/CPU survival mismatch at pos " + std::to_string(i));
            }
            for (int i = 0; i < 15 * 16; ++i) {
                CHECK_TRUE(g_q[i] == c_q[i], "Bellman GPU/CPU one-hot mismatch");
            }
        }
        cudaFree(d_pred); cudaFree(d_succ); cudaFree(d_cand); cudaFree(d_gate);
        cudaFree(d_q); cudaFree(d_surv); cudaFree(d_ids); cudaFree(d_anchor); cudaFree(d_cnt);
    }

    // Optimality test: row 0 has cand 0 (p=0.51, dead end at r=1 with uniform 1/16) vs cand 1 (p=0.49, deterministic chain of 1.0!).
    {
        std::vector<kern::DraftCand> cand(15 * 16);
        for (int r = 0; r < 15; ++r)
            for (int c = 0; c < 16; ++c)
                cand[r * 16 + c] = {0.0f, r * 16 + c};
        std::vector<float> s0(16, -20.0f);
        s0[0] = std::log(0.51f);
        s0[1] = std::log(0.49f);
        std::vector<float> sp(14 * 16 * 16, 0.0f);
        // For parent cand 1 at r=0 -> deterministic cand 0 at r=1
        for (int c = 0; c < 16; ++c) sp[1 * 16 + c] = (c == 0) ? 20.0f : -20.0f;
        int32_t ids[16] = {};
        float surv[16] = {};
        cpu_dflash_bellman_from_scores(cand.data(), nullptr, s0.data(), sp.data(), 0, 256, 1.0f, false, ids, nullptr, surv);
        CHECK_EQ(ids[1], 1, "Bellman DP must pick p=0.49 continuation over p=0.51 dead end");
        CHECK_TRUE(surv[1] > 0.45f && surv[2] > 0.45f, "Bellman survival probs must reflect chosen chain");
    }
    std::printf("[PASS] test_bellman_selector_parity_and_optimality\n");
}

static void test_tree_builder_invariants_and_parity() {
    namespace kern = strata::glimmer::kernels;
    constexpr int V = 128;
    std::mt19937 rng(987654321u);
    std::uniform_real_distribution<float> ud(-0.2f, 0.2f);
    std::uniform_real_distribution<float> sd(-2.5f, 2.5f);

    for (int rank : {256, 65}) {
        std::vector<__nv_bfloat16> h_pred(static_cast<size_t>(V) * rank), h_succ(static_cast<size_t>(V) * rank);
        std::vector<uint16_t> h_pred_u16(static_cast<size_t>(V) * rank), h_succ_u16(static_cast<size_t>(V) * rank);
        for (size_t i = 0; i < h_pred.size(); ++i) {
            h_pred[i] = __float2bfloat16(ud(rng));
            h_succ[i] = __float2bfloat16(ud(rng));
            std::memcpy(&h_pred_u16[i], &h_pred[i], 2);
            std::memcpy(&h_succ_u16[i], &h_succ[i], 2);
        }
        std::vector<float> h_gate(15u * rank);
        for (float& g : h_gate) g = ud(rng) * 1.5f;
        std::vector<kern::DraftCand> h_cand(15u * 16u);
        for (int r = 0; r < 15; ++r) {
            for (int c = 0; c < 16; ++c) {
                h_cand[r * 16 + c] = {sd(rng), (r * 5 + c * 7) % V};
            }
        }
        const int32_t anchor = 9;
        // Also test degenerate sparse candidate counts (< 15 valid edges total).
        for (int sparse = 0; sparse < 2; ++sparse) {
            std::vector<uint8_t> h_cnt(15u, sparse ? 0u : 16u);
            if (sparse) { h_cnt[0] = 2u; h_cnt[1] = 2u; }

            __nv_bfloat16 *d_pred = nullptr, *d_succ = nullptr;
            kern::DraftCand* d_cand = nullptr;
            float *d_gate = nullptr, *d_prob = nullptr;
            int32_t *d_ids = nullptr, *d_par = nullptr, *d_dep = nullptr, *d_anchor = nullptr;
            uint16_t* d_mask = nullptr;
            uint8_t* d_cnt = nullptr;
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * 2));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * 2));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_cand, h_cand.size() * sizeof(kern::DraftCand)));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_ids, 16 * 4));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_par, 16 * 4));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_dep, 16 * 4));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_mask, 16 * 2));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_prob, 16 * 4));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_anchor, 4));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_cnt, 15));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * 2, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * 2, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_cand, h_cand.data(), h_cand.size() * sizeof(kern::DraftCand), cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_anchor, &anchor, 4, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), 15, cudaMemcpyHostToDevice));

            const float tau = 2.0f;
            kern::launch_dflash_tree_select16(
                d_pred, d_succ, d_cand, d_gate, d_ids, d_par, d_dep, d_mask, d_prob,
                d_anchor, rank, V, tau, d_cnt, 0);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            int32_t g_ids[16], g_par[16], g_dep[16];
            uint16_t g_mask[16];
            float g_prob[16];
            GLIMMER_CUDA_CHECK(cudaMemcpy(g_ids, d_ids, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(g_par, d_par, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(g_dep, d_dep, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(g_mask, d_mask, 32, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(g_prob, d_prob, 64, cudaMemcpyDeviceToHost));

            const DFlashTreePlan cp = cpu_dflash_tree_select16(
                h_pred_u16.data(), h_succ_u16.data(), h_cand.data(), h_gate.data(),
                anchor, rank, V, tau, h_cnt.data());

            CHECK_EQ(g_par[0], -1, "Tree root parent must be -1");
            CHECK_EQ(g_dep[0], 0, "Tree root depth must be 0");
            CHECK_EQ(g_mask[0], 1, "Tree root mask must be 1");
            for (int i = 0; i < 16; ++i) {
                CHECK_EQ(g_ids[i], cp.token_ids[i], "Tree id mismatch at node " + std::to_string(i));
                CHECK_EQ(g_par[i], cp.parent[i], "Tree parent mismatch at node " + std::to_string(i));
                CHECK_EQ(g_dep[i], cp.depth[i], "Tree depth mismatch at node " + std::to_string(i));
                CHECK_EQ(static_cast<int>(g_mask[i]), static_cast<int>(cp.attn_mask[i]),
                         "Tree mask mismatch at node " + std::to_string(i));
                CHECK_TRUE(std::fabs(g_prob[i] - cp.node_prob[i]) <= 1e-4f,
                           "Tree prob mismatch at node " + std::to_string(i));
                if (i > 0 && g_par[i] != -2) {
                    CHECK_TRUE(g_par[i] >= 0 && g_par[i] < i, "Tree parent must be topologically earlier");
                    CHECK_EQ(g_dep[i], g_dep[g_par[i]] + 1, "Tree depth invariant violated");
                    CHECK_EQ(static_cast<int>(g_mask[i]),
                             static_cast<int>(g_mask[g_par[i]] | (uint16_t(1u) << i)),
                             "Tree ancestor mask invariant violated");
                    CHECK_TRUE(g_prob[i] <= g_prob[i - 1] + 1e-5f, "Tree probs must be non-increasing");
                }
                if (sparse && i >= 7) {
                    CHECK_EQ(g_par[i], -2, "Sparse padding node must have parent=-2");
                }
            }
            // Also verify calibrated non-default (beta0=0.5, beta_deep=0.5, gamma=0.85) GPU vs CPU parity.
            {
                const float b0 = 0.5f, bd = 0.5f, gm = 0.85f;
                kern::launch_dflash_tree_select16(
                    d_pred, d_succ, d_cand, d_gate, d_ids, d_par, d_dep, d_mask, d_prob,
                    d_anchor, rank, V, 1.5f, d_cnt, 0, b0, bd, gm);
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                GLIMMER_CUDA_CHECK(cudaMemcpy(g_ids, d_ids, 64, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(g_par, d_par, 64, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(g_dep, d_dep, 64, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(g_mask, d_mask, 32, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(g_prob, d_prob, 64, cudaMemcpyDeviceToHost));
                const DFlashTreePlan cp_cal = cpu_dflash_tree_select16(
                    h_pred_u16.data(), h_succ_u16.data(), h_cand.data(), h_gate.data(),
                    anchor, rank, V, 1.5f, h_cnt.data(), b0, bd, gm);
                for (int i = 0; i < 16; ++i) {
                    CHECK_EQ(g_ids[i], cp_cal.token_ids[i], "Calibrated tree id mismatch at node " + std::to_string(i));
                    CHECK_EQ(g_par[i], cp_cal.parent[i], "Calibrated tree parent mismatch at node " + std::to_string(i));
                    CHECK_EQ(g_dep[i], cp_cal.depth[i], "Calibrated tree depth mismatch at node " + std::to_string(i));
                    CHECK_EQ(static_cast<int>(g_mask[i]), static_cast<int>(cp_cal.attn_mask[i]),
                             "Calibrated tree mask mismatch at node " + std::to_string(i));
                    CHECK_TRUE(std::fabs(g_prob[i] - cp_cal.node_prob[i]) <= 1e-4f,
                               "Calibrated tree prob mismatch at node " + std::to_string(i));
                }
            }
            cudaFree(d_pred); cudaFree(d_succ); cudaFree(d_cand); cudaFree(d_gate);
            cudaFree(d_ids); cudaFree(d_par); cudaFree(d_dep); cudaFree(d_mask);
            cudaFree(d_prob); cudaFree(d_anchor); cudaFree(d_cnt);
        }
    }
    std::printf("[PASS] test_tree_builder_invariants_and_parity (default & calibrated)\n");
}

static void test_tree_attention_and_rope_exactness(const TempDir& tmp) {
    const auto tgt_path = tmp.path / "target_tree_gqa16.gguf";
    SynthTargetSpec ts;
    ts.n_layers = 4;
    ts.n_embd = 6656;
    ts.n_ff = 256;
    ts.n_head = 32;
    ts.n_kv = 2;
    ts.head_dim = 128;
    ts.vocab = 64;
    ts.sw_win = 16;
    ts.mat_type = 1; // FP16 (zero Q8_1 quantization discontinuity)
    write_synthetic_target_gguf(tgt_path, ts);

    GlimmerEngineOptions opt{};
    opt.target_gguf = tgt_path.string();
    opt.max_context = 2560;
    opt.prefill_chunk = 256;
    opt.kv_mode = KvMode::Fp16;
    opt.swa_kv_mode = KvMode::Fp16;
    GlimmerEngine eng(opt);
    CHECK_TRUE(eng.impl_->target_swa_ring_cap > 0 && eng.impl_->target_swa_ring_cap < 276,
               "Expected active SWA ring wraparound");
    auto& w = eng.impl_->ws[0];
    w.df_tree_depth = w.alloc<int32_t>(16u);
    w.df_tree_mask = w.alloc<uint16_t>(16u);

    // Branching 16-node tree with depths 0..5 across multiple sibling branches.
    const int32_t toks[16]   = {3,  5, 11, 19,  7, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 13};
    const int32_t parent[16] = {-1, 0,  0,  0,  1,  1,  2,  3,  4,  5,  6,  8,  9, 10, 11,  2};
    int32_t depth[16] = {};
    uint16_t mask[16] = {};
    depth[0] = 0; mask[0] = 1u;
    for (int i = 1; i < 16; ++i) {
        depth[i] = depth[parent[i]] + 1;
        mask[i] = static_cast<uint16_t>(mask[parent[i]] | (uint16_t(1u) << i));
    }

    // Test BOTH pre-wrap (prefix=4) and post-wrap (prefix=276 > swa_ring_cap=272)
    float worst_diff = 0.0f;
    for (int prefix_len : {4, 276}) {
        std::vector<int32_t> prefix(static_cast<size_t>(prefix_len));
        for (int i = 0; i < prefix_len; ++i) prefix[i] = (i * 5 + 1) % 60;

        auto run_chunked = [&](const std::vector<int32_t>& ids, LogitMode final_mode) {
            const int n = static_cast<int>(ids.size());
            for (int off = 0; off < n; off += 256) {
                const int len = std::min(256, n - off);
                const bool last = (off + len >= n);
                eng.impl_->forward_target(ids.data() + off, len, off,
                                          last ? final_mode : LogitMode::None, false);
            }
        };

        // Run tree verify once after chunked prefix prefill (respects prefill_chunk=256).
        eng.invalidate_cache();
        run_chunked(prefix, LogitMode::None);
        GLIMMER_CUDA_CHECK(cudaMemcpy(w.df_tree_depth, depth, 16 * 4, cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(w.df_tree_mask, mask, 16 * 2, cudaMemcpyHostToDevice));
        eng.impl_->active_tree_verify = true;
        eng.impl_->forward_target(toks, 16, prefix_len, LogitMode::AllRaw, false);
        eng.impl_->active_tree_verify = false;
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        const int V = ts.vocab;
        std::vector<float> tree_logits(16u * V);
        GLIMMER_CUDA_CHECK(cudaMemcpy(tree_logits.data(), w.logits, 16u * V * sizeof(float), cudaMemcpyDeviceToHost));

        // Compare EVERY node against fresh sequential T=1 along its exact root-to-node path!
        for (int node = 0; node < 16; ++node) {
            std::vector<int32_t> path;
            for (int cur = node; cur >= 0; cur = parent[cur]) path.push_back(toks[cur]);
            std::reverse(path.begin(), path.end());
            std::vector<int32_t> seq = prefix;
            seq.insert(seq.end(), path.begin(), path.end());
            eng.invalidate_cache();
            run_chunked(seq, LogitMode::LastRaw);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            std::vector<float> ref_logits(static_cast<size_t>(V));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ref_logits.data(), w.logits, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
            float max_diff = 0.0f;
            int arg_t = 0, arg_r = 0;
            for (int j = 0; j < V; ++j) {
                max_diff = std::max(max_diff, std::fabs(tree_logits[node * V + j] - ref_logits[j]));
                if (tree_logits[node * V + j] > tree_logits[node * V + arg_t]) arg_t = j;
                if (ref_logits[j] > ref_logits[arg_r]) arg_r = j;
            }
            CHECK_EQ(arg_t, arg_r,
                     "Tree logit argmax mismatch at prefix=" + std::to_string(prefix_len) +
                     " node=" + std::to_string(node));
            worst_diff = std::max(worst_diff, max_diff);
            CHECK_TRUE(max_diff < 5e-2f,
                       "Tree logit drift too large at prefix=" + std::to_string(prefix_len) +
                       " node=" + std::to_string(node) + " max_diff=" + std::to_string(max_diff));
        }
    }
    std::printf("[PASS] test_tree_attention_and_rope_exactness (pre-wrap & post-wrap, ring_cap=%d, worst_diff=%.6f)\n",
                eng.impl_->target_swa_ring_cap, worst_diff);
}

static void test_tree_kv_and_tap_compaction_parity(const TempDir& tmp) {
    const auto tgt_path = tmp.path / "target_tree_e2e.gguf";
    const auto dft_path = tmp.path / "draft_tree_e2e.gguf";
    SynthTargetSpec ts;
    ts.n_layers = 5;
    ts.n_embd = 6656;
    ts.n_ff = 256;
    ts.n_head = 32;
    ts.n_kv = 2;
    ts.head_dim = 128;
    ts.vocab = 64;
    ts.sw_win = 16;
    ts.mat_type = 1; // FP16 (zero Q8_1 quantization discontinuity)
    write_synthetic_target_gguf(tgt_path, ts);

    SynthDraftSpec ds;
    ds.n_embd = 6656;
    ds.n_ff = 256;
    ds.n_head = 2;
    ds.n_kv = 2;
    ds.head_dim = 128;
    ds.vocab = 64;
    ds.sw_win = 16;
    ds.selector_rank = 65;
    write_synthetic_draft_gguf(dft_path, ds);

    std::vector<int32_t> prompt(20);
    for (int i = 0; i < 20; ++i) prompt[i] = (i * 3 + 2) % 50;
    SampleOptions greedy;
    greedy.temperature = 0.0f;

    GlimmerEngineOptions p_opt{};
    p_opt.target_gguf = tgt_path.string();
    p_opt.max_context = 512;
    p_opt.kv_mode = KvMode::Fp16;
    p_opt.suffix_mode = 0;
    GlimmerEngine plain_eng(p_opt);
    RunStats st_p{};
    const auto ref = plain_eng.generate(prompt, 32, greedy, false, st_p);

    for (int adapt : {0, 1}) {
        GlimmerEngineOptions t_opt{};
        t_opt.target_gguf = tgt_path.string();
        t_opt.draft_gguf = dft_path.string();
        t_opt.max_context = 512;
        t_opt.kv_mode = KvMode::Fp16;
        t_opt.suffix_mode = 0;
        t_opt.df2_selector = 3; // Tree
        t_opt.df2_tau = 1.5f;
        t_opt.df2_adaptive = adapt;
        GlimmerEngine tree_eng(t_opt);
        RunStats st_t{};
        const auto got = tree_eng.generate(prompt, 32, greedy, false, st_t);
        CHECK_EQ(static_cast<int>(got.size()), static_cast<int>(ref.size()), "Tree e2e length mismatch");
        CHECK_TRUE(got == ref,
                   std::string("Tree e2e token mismatch vs plain T=1 (adapt=") + std::to_string(adapt) + ")");
    }
    std::printf("[PASS] test_tree_kv_and_tap_compaction_parity (fixed & adaptive)\n");
}

static void test_tree_compact_dev_parity() {
    namespace kern = strata::glimmer::kernels;
    constexpr int kLayers = 2;
    constexpr int kRows = 64;
    constexpr int kRowWords = 128; // 512 bytes/row
    constexpr int kTapStride = 640;

    std::mt19937 rng(20261227u);
    std::vector<uint32_t> init_k(kLayers * kRows * kRowWords);
    std::vector<uint32_t> init_v(kLayers * kRows * kRowWords);
    std::vector<float> init_taps(16u * kTapStride);
    for (size_t i = 0; i < init_k.size(); ++i) { init_k[i] = rng(); init_v[i] = rng(); }
    for (size_t i = 0; i < init_taps.size(); ++i) init_taps[i] = static_cast<float>(rng() % 10000) * 0.001f;

    struct Case { const char* name; int pos0; int commit_n; int8_t src[16]; };
    const Case cases[3] = {
        {"branching_wrapped", 60, 4, {0, 2, 7, 11}},
        {"identity",          12, 3, {0, 1, 2}},
        {"commit1_noop",      20, 1, {0}},
    };

    for (const auto& cs : cases) {
        TreeCompactIndices idx{};
        idx.commit_n = cs.commit_n;
        for (int i = 0; i < cs.commit_n; ++i) idx.src[i] = cs.src[i];

        uint32_t *ka[2], *va[2], *kb[2], *vb[2];
        float *ta = nullptr, *tb = nullptr;
        void **d_kpa = nullptr, **d_vpa = nullptr, **d_kpb = nullptr, **d_vpb = nullptr;
        int32_t *d_caps = nullptr, *d_rb = nullptr, *d_pos0 = nullptr;
        TreeCompactIndices* d_idx = nullptr;
        const size_t layer_bytes = static_cast<size_t>(kRows) * kRowWords * 4u;
        const size_t tap_bytes = init_taps.size() * sizeof(float);
        int32_t h_caps[2] = {0, 64}; // layer 0 linear, layer 1 SWA ring cap 64 (wraps past 64)
        int32_t h_rb[2] = {kRowWords * 4, kRowWords * 4};
        for (int l = 0; l < 2; ++l) {
            GLIMMER_CUDA_CHECK(cudaMalloc(&ka[l], layer_bytes));
            GLIMMER_CUDA_CHECK(cudaMalloc(&va[l], layer_bytes));
            GLIMMER_CUDA_CHECK(cudaMalloc(&kb[l], layer_bytes));
            GLIMMER_CUDA_CHECK(cudaMalloc(&vb[l], layer_bytes));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ka[l], init_k.data() + l * kRows * kRowWords, layer_bytes, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(va[l], init_v.data() + l * kRows * kRowWords, layer_bytes, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(kb[l], init_k.data() + l * kRows * kRowWords, layer_bytes, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(vb[l], init_v.data() + l * kRows * kRowWords, layer_bytes, cudaMemcpyHostToDevice));
        }
        if (cs.pos0 + 12 > kRows) h_caps[0] = 64;
        void* h_kpa[2] = {ka[0], ka[1]};
        void* h_vpa[2] = {va[0], va[1]};
        void* h_kpb[2] = {kb[0], kb[1]};
        void* h_vpb[2] = {vb[0], vb[1]};
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_kpa, 2 * sizeof(void*)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_vpa, 2 * sizeof(void*)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_kpb, 2 * sizeof(void*)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_vpb, 2 * sizeof(void*)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_caps, 2 * sizeof(int32_t)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_rb, 2 * sizeof(int32_t)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_pos0, sizeof(int32_t)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_idx, sizeof(TreeCompactIndices)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&ta, tap_bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&tb, tap_bytes));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_kpa, h_kpa, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_vpa, h_vpa, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_kpb, h_kpb, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_vpb, h_vpb, 2 * sizeof(void*), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_caps, h_caps, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_rb, h_rb, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_pos0, &cs.pos0, sizeof(int32_t), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_idx, &idx, sizeof(TreeCompactIndices), cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(ta, init_taps.data(), tap_bytes, cudaMemcpyHostToDevice));
        GLIMMER_CUDA_CHECK(cudaMemcpy(tb, init_taps.data(), tap_bytes, cudaMemcpyHostToDevice));

        if (idx.commit_n > 1 && !idx.is_identity()) {
            kern::k_compact_tree_kv_bytes<<<kLayers, 256, 0, 0>>>(d_kpa, d_vpa, d_caps, d_rb, cs.pos0, idx);
            kern::k_compact_tree_taps<<<(kTapStride + 255) / 256, 256, 0, 0>>>(ta, kTapStride, idx);
        }
        kern::k_compact_tree_kv_bytes_dev<<<kLayers, 256, 0, 0>>>(d_kpb, d_vpb, d_caps, d_rb, d_pos0, d_idx);
        kern::k_compact_tree_taps_dev<<<(kTapStride + 255) / 256, 256, 0, 0>>>(tb, kTapStride, d_idx);
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint32_t> out_a(kRows * kRowWords), out_b(kRows * kRowWords);
        for (int l = 0; l < 2; ++l) {
            GLIMMER_CUDA_CHECK(cudaMemcpy(out_a.data(), ka[l], layer_bytes, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(out_b.data(), kb[l], layer_bytes, cudaMemcpyDeviceToHost));
            CHECK_TRUE(out_a == out_b, std::string("compact_dev K mismatch in case ") + cs.name);
            GLIMMER_CUDA_CHECK(cudaMemcpy(out_a.data(), va[l], layer_bytes, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(out_b.data(), vb[l], layer_bytes, cudaMemcpyDeviceToHost));
            CHECK_TRUE(out_a == out_b, std::string("compact_dev V mismatch in case ") + cs.name);
            cudaFree(ka[l]); cudaFree(va[l]); cudaFree(kb[l]); cudaFree(vb[l]);
        }
        std::vector<float> tout_a(init_taps.size()), tout_b(init_taps.size());
        GLIMMER_CUDA_CHECK(cudaMemcpy(tout_a.data(), ta, tap_bytes, cudaMemcpyDeviceToHost));
        GLIMMER_CUDA_CHECK(cudaMemcpy(tout_b.data(), tb, tap_bytes, cudaMemcpyDeviceToHost));
        CHECK_TRUE(tout_a == tout_b, std::string("compact_dev taps mismatch in case ") + cs.name);
        cudaFree(d_kpa); cudaFree(d_vpa); cudaFree(d_kpb); cudaFree(d_vpb);
        cudaFree(d_caps); cudaFree(d_rb); cudaFree(d_pos0); cudaFree(d_idx);
        cudaFree(ta); cudaFree(tb);
    }
    std::printf("[PASS] test_tree_compact_dev_parity (branching/wrapped, identity, commit1)\n");
}

// ============================================================================
// Test 28: Exact full-vocab logZ alpha coverage inside topk16 epilogue
// ============================================================================
static void test_topk16_logz_alpha_exactness() {
    std::mt19937 rng(0x70261227u);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    constexpr int kRows = 4;
    const int vocabs[2] = {4096, 4097};
    const float scale = 0.85f;
    const float softcap = 30.0f;

    auto epilogue_f64 = [&](float x) -> double {
        double v = static_cast<double>(x) * static_cast<double>(scale);
        if (softcap > 0.0f) v = static_cast<double>(softcap) * std::tanh(v / static_cast<double>(softcap));
        return v;
    };

    for (int vi = 0; vi < 2; ++vi) {
        const int V = vocabs[vi];
        std::vector<float> h_logits(static_cast<size_t>(kRows) * static_cast<size_t>(V));
        for (int r = 0; r < kRows; ++r) {
            float* row = h_logits.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
            for (int c = 0; c < V; ++c) {
                if (r == 0) {
                    // Peaked: alpha ~ 1.0
                    row[c] = (c < 12) ? (18.0f - 0.15f * c) : (-5.0f + ud(rng));
                } else if (r == 1) {
                    // Flat: small top-16 coverage alpha
                    row[c] = 1.0f + 0.05f * ud(rng);
                } else if (r == 2) {
                    // Mixed with NaNs and sharp outliers
                    row[c] = (c % 503 == 7) ? std::numeric_limits<float>::quiet_NaN()
                                            : ((c % 257 == 3) ? (6.5f + ud(rng)) : (0.5f + 0.8f * ud(rng)));
                } else {
                    // Negative shifted values with softcap saturation
                    row[c] = (c == 4000) ? 45.0f : ((c == 17) ? 43.0f : (-2.0f + 2.0f * ud(rng)));
                }
            }
        }

        float *d_logits = nullptr, *d_lse_m = nullptr, *d_lse_s = nullptr, *d_alpha = nullptr;
        kern::DraftCand *d_part = nullptr, *d_out = nullptr;
        uint8_t *d_part_cnt = nullptr, *d_cnt = nullptr;
        constexpr int kSplits = 16;
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_part, static_cast<size_t>(kRows) * kSplits * 16u * sizeof(kern::DraftCand)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_part_cnt, static_cast<size_t>(kRows) * kSplits));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_lse_m, static_cast<size_t>(kRows) * kSplits * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_lse_s, static_cast<size_t>(kRows) * kSplits * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(kRows) * 16u * sizeof(kern::DraftCand)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_cnt, static_cast<size_t>(kRows)));
        GLIMMER_CUDA_CHECK(cudaMalloc(&d_alpha, static_cast<size_t>(kRows) * sizeof(float)));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

        kern::launch_logits_epilogue_topk16(
            d_logits, d_part, d_part_cnt, d_out, d_cnt,
            kRows, V, scale, softcap, 0,
            d_lse_m, d_lse_s, d_alpha);
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<kern::DraftCand> g_out(static_cast<size_t>(kRows) * 16u);
        std::vector<uint8_t> g_cnt(kRows);
        std::vector<float> g_alpha(kRows);
        GLIMMER_CUDA_CHECK(cudaMemcpy(g_out.data(), d_out, g_out.size() * sizeof(kern::DraftCand), cudaMemcpyDeviceToHost));
        GLIMMER_CUDA_CHECK(cudaMemcpy(g_cnt.data(), d_cnt, kRows, cudaMemcpyDeviceToHost));
        GLIMMER_CUDA_CHECK(cudaMemcpy(g_alpha.data(), d_alpha, kRows * sizeof(float), cudaMemcpyDeviceToHost));

        for (int r = 0; r < kRows; ++r) {
            const float* row = h_logits.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
            std::vector<std::pair<double, int>> vals;
            vals.reserve(static_cast<size_t>(V));
            double mx = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < V; ++c) {
                if (std::isnan(row[c])) continue;
                const double v = epilogue_f64(row[c]);
                if (!std::isfinite(v)) continue;
                vals.emplace_back(v, c);
                if (v > mx) mx = v;
            }
            std::sort(vals.begin(), vals.end(), [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            double sum_full = 0.0, sum_top16 = 0.0;
            for (size_t i = 0; i < vals.size(); ++i) {
                const double e = std::exp(vals[i].first - mx);
                sum_full += e;
                if (i < 16) sum_top16 += e;
            }
            const float ref_alpha = static_cast<float>(std::max(1e-4, std::min(1.0, sum_top16 / sum_full)));
            CHECK_EQ(static_cast<int>(g_cnt[r]), 16, "topk16 valid count mismatch");
            for (int k = 0; k < 16; ++k) {
                CHECK_EQ(g_out[r * 16 + k].id, vals[k].second,
                         "topk16 id mismatch V=" + std::to_string(V) + " r=" + std::to_string(r) + " k=" + std::to_string(k));
            }
            const float diff = std::fabs(g_alpha[r] - ref_alpha);
            CHECK_TRUE(diff <= 1e-4f,
                       "logZ alpha mismatch V=" + std::to_string(V) + " r=" + std::to_string(r) +
                       " got=" + std::to_string(g_alpha[r]) + " ref=" + std::to_string(ref_alpha) +
                       " diff=" + std::to_string(diff));
        }

        cudaFree(d_logits); cudaFree(d_part); cudaFree(d_part_cnt);
        cudaFree(d_lse_m); cudaFree(d_lse_s); cudaFree(d_out); cudaFree(d_cnt); cudaFree(d_alpha);
    }
    std::printf("[PASS] test_topk16_logz_alpha_exactness (s1+s2 V=4096 & single-pass V=4097)\n");
}

// ============================================================================
// Test 29: Fast 15-CTA vectorized prob lattice vs single-CTA & CPU reference
// ============================================================================
static void test_fast_lattice_tree16_parity() {
    std::mt19937 rng(0xD51A771Cu);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sd(-2.0f, 3.0f);
    constexpr int V = 128;
    const int ranks[2] = {256, 64};

    for (int ri = 0; ri < 2; ++ri) {
        const int rank = ranks[ri];
        std::vector<__nv_bfloat16> h_pred(static_cast<size_t>(V) * static_cast<size_t>(rank));
        std::vector<__nv_bfloat16> h_succ(static_cast<size_t>(V) * static_cast<size_t>(rank));
        std::vector<uint16_t> h_pred_u16(h_pred.size()), h_succ_u16(h_succ.size());
        for (size_t i = 0; i < h_pred.size(); ++i) {
            h_pred[i] = __float2bfloat16(ud(rng));
            h_succ[i] = __float2bfloat16(ud(rng));
            std::memcpy(&h_pred_u16[i], &h_pred[i], 2);
            std::memcpy(&h_succ_u16[i], &h_succ[i], 2);
        }
        std::vector<float> h_gate(15u * static_cast<size_t>(rank));
        for (float& g : h_gate) g = ud(rng) * 1.4f;
        std::vector<kern::DraftCand> h_cand(15u * 16u);
        for (int r = 0; r < 15; ++r) {
            for (int c = 0; c < 16; ++c) {
                h_cand[r * 16 + c] = {sd(rng), (r * 7 + c * 11 + ri * 3) % V};
            }
        }
        std::vector<float> h_alpha(15u);
        for (int r = 0; r < 15; ++r) {
            h_alpha[r] = std::max(0.15f, std::min(1.0f, 0.95f - 0.05f * r));
        }
        const int32_t anchor = 13;
        const float tau = 1.25f, tau_ramp = 0.15f, b0 = 0.5f, bd = 0.5f, gm = 0.95f, lz = 1.0f;

        for (int sparse = 0; sparse < 2; ++sparse) {
            std::vector<uint8_t> h_cnt(15u, 16u);
            if (sparse) {
                h_cnt[0] = 5u; h_cnt[1] = 4u; h_cnt[2] = 0u;
                for (int r = 3; r < 15; ++r) h_cnt[r] = 2u;
            }
            __nv_bfloat16 *d_pred = nullptr, *d_succ = nullptr;
            kern::DraftCand* d_cand = nullptr;
            float *d_gate = nullptr, *d_alpha = nullptr, *d_lat = nullptr;
            float *d_prob_a = nullptr, *d_prob_b = nullptr;
            int32_t *d_ids_a = nullptr, *d_par_a = nullptr, *d_dep_a = nullptr;
            int32_t *d_ids_b = nullptr, *d_par_b = nullptr, *d_dep_b = nullptr;
            int32_t* d_anchor = nullptr;
            uint16_t *d_mask_a = nullptr, *d_mask_b = nullptr;
            uint8_t* d_cnt = nullptr;

            GLIMMER_CUDA_CHECK(cudaMalloc(&d_pred, h_pred.size() * 2));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_succ, h_succ.size() * 2));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_cand, h_cand.size() * sizeof(kern::DraftCand)));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_alpha, 15u * sizeof(float)));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_lat, 15u * 16u * 16u * sizeof(float)));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_ids_a, 64)); GLIMMER_CUDA_CHECK(cudaMalloc(&d_ids_b, 64));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_par_a, 64)); GLIMMER_CUDA_CHECK(cudaMalloc(&d_par_b, 64));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_dep_a, 64)); GLIMMER_CUDA_CHECK(cudaMalloc(&d_dep_b, 64));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_mask_a, 32)); GLIMMER_CUDA_CHECK(cudaMalloc(&d_mask_b, 32));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_prob_a, 64)); GLIMMER_CUDA_CHECK(cudaMalloc(&d_prob_b, 64));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_anchor, 4));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_cnt, 15));

            GLIMMER_CUDA_CHECK(cudaMemcpy(d_pred, h_pred.data(), h_pred.size() * 2, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_succ, h_succ.data(), h_succ.size() * 2, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_cand, h_cand.data(), h_cand.size() * sizeof(kern::DraftCand), cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_alpha, h_alpha.data(), 15u * sizeof(float), cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_anchor, &anchor, 4, cudaMemcpyHostToDevice));
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), 15, cudaMemcpyHostToDevice));

            // Single-CTA reference path
            kern::launch_dflash_tree_select16(
                d_pred, d_succ, d_cand, d_gate, d_ids_a, d_par_a, d_dep_a, d_mask_a, d_prob_a,
                d_anchor, rank, V, tau, d_cnt, 0, b0, bd, gm, nullptr, d_alpha, tau_ramp, lz);
            // Fast 15-CTA lattice path
            kern::launch_dflash_tree_select16(
                d_pred, d_succ, d_cand, d_gate, d_ids_b, d_par_b, d_dep_b, d_mask_b, d_prob_b,
                d_anchor, rank, V, tau, d_cnt, 0, b0, bd, gm, d_lat, d_alpha, tau_ramp, lz);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            int32_t ga_ids[16], ga_par[16], ga_dep[16], gb_ids[16], gb_par[16], gb_dep[16];
            uint16_t ga_mask[16], gb_mask[16];
            float ga_prob[16], gb_prob[16];
            GLIMMER_CUDA_CHECK(cudaMemcpy(ga_ids, d_ids_a, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ga_par, d_par_a, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ga_dep, d_dep_a, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ga_mask, d_mask_a, 32, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ga_prob, d_prob_a, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(gb_ids, d_ids_b, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(gb_par, d_par_b, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(gb_dep, d_dep_b, 64, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(gb_mask, d_mask_b, 32, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(gb_prob, d_prob_b, 64, cudaMemcpyDeviceToHost));

            const DFlashTreePlan cp = cpu_dflash_tree_select16(
                h_pred_u16.data(), h_succ_u16.data(), h_cand.data(), h_gate.data(),
                anchor, rank, V, tau, h_cnt.data(), b0, bd, gm, h_alpha.data(), tau_ramp, lz);

            for (int i = 0; i < 16; ++i) {
                CHECK_EQ(gb_ids[i], ga_ids[i], "Fast lattice vs 1-CTA id mismatch node " + std::to_string(i));
                CHECK_EQ(gb_par[i], ga_par[i], "Fast lattice vs 1-CTA parent mismatch node " + std::to_string(i));
                CHECK_EQ(gb_dep[i], ga_dep[i], "Fast lattice vs 1-CTA depth mismatch node " + std::to_string(i));
                CHECK_EQ(static_cast<int>(gb_mask[i]), static_cast<int>(ga_mask[i]), "Fast lattice vs 1-CTA mask mismatch");
                CHECK_TRUE(std::fabs(gb_prob[i] - ga_prob[i]) <= 1e-5f, "Fast lattice vs 1-CTA prob mismatch");

                CHECK_EQ(gb_ids[i], cp.token_ids[i], "Fast lattice vs CPU id mismatch node " + std::to_string(i));
                CHECK_EQ(gb_par[i], cp.parent[i], "Fast lattice vs CPU parent mismatch node " + std::to_string(i));
                CHECK_EQ(gb_dep[i], cp.depth[i], "Fast lattice vs CPU depth mismatch node " + std::to_string(i));
                CHECK_EQ(static_cast<int>(gb_mask[i]), static_cast<int>(cp.attn_mask[i]), "Fast lattice vs CPU mask mismatch");
                CHECK_TRUE(std::fabs(gb_prob[i] - cp.node_prob[i]) <= 1e-5f, "Fast lattice vs CPU prob mismatch");
            }

            cudaFree(d_pred); cudaFree(d_succ); cudaFree(d_cand); cudaFree(d_gate); cudaFree(d_alpha); cudaFree(d_lat);
            cudaFree(d_ids_a); cudaFree(d_par_a); cudaFree(d_dep_a); cudaFree(d_mask_a); cudaFree(d_prob_a);
            cudaFree(d_ids_b); cudaFree(d_par_b); cudaFree(d_dep_b); cudaFree(d_mask_b); cudaFree(d_prob_b);
            cudaFree(d_anchor); cudaFree(d_cnt);
        }
    }
    std::printf("[PASS] test_fast_lattice_tree16_parity (rank=256 uint4 & rank=64, logZ & tau_ramp)\n");
}

// ============================================================================
// Test 30: Exact tree-depth k_verify_exp_race parity (top_k<=64 & full-vocab)
// ============================================================================
static void test_tree_ze_exp_race_exactness() {
    std::mt19937 rng(0xE9F8ACEDu);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    constexpr int W = 16;
    constexpr int V = 2048;
    constexpr uint64_t kSeed = 0x123456789ABCDEF0ULL;
    constexpr uint64_t kPos0 = 37ULL;
    const int32_t h_depth[W] = {0, 1, 1, 2, 2, 2, 3, 3, 1, 4, 4, 5, 2, 3, 6, 7};

    std::vector<float> h_logits(static_cast<size_t>(W) * static_cast<size_t>(V));
    for (float& x : h_logits) x = nd(rng);

    float* d_logits = nullptr;
    int32_t *d_depth = nullptr, *d_out_tree = nullptr, *d_out_one = nullptr;
    GLIMMER_CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    GLIMMER_CUDA_CHECK(cudaMalloc(&d_depth, W * sizeof(int32_t)));
    GLIMMER_CUDA_CHECK(cudaMalloc(&d_out_tree, W * sizeof(int32_t)));
    GLIMMER_CUDA_CHECK(cudaMalloc(&d_out_one, sizeof(int32_t)));
    GLIMMER_CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    GLIMMER_CUDA_CHECK(cudaMemcpy(d_depth, h_depth, W * sizeof(int32_t), cudaMemcpyHostToDevice));

    struct Case { int top_k; float top_p; float min_p; float temp; const char* name; };
    const Case cases[2] = {
        {40, 0.9f, 0.05f, 0.7f, "top64"},
        {0,  0.9f, 0.0f,  0.8f, "fullvocab"},
    };
    for (const auto& cs : cases) {
        const float inv_t = 1.0f / cs.temp;
        kern::k_verify_exp_race<<<W, 256, 0, 0>>>(
            d_logits, nullptr, d_out_tree, nullptr,
            V, inv_t, cs.top_k, cs.top_p, cs.min_p, kSeed, kPos0, d_depth);
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        int32_t got[W];
        GLIMMER_CUDA_CHECK(cudaMemcpy(got, d_out_tree, W * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int u = 0; u < W; ++u) {
            kern::k_verify_exp_race<<<1, 256, 0, 0>>>(
                d_logits + static_cast<size_t>(u) * static_cast<size_t>(V),
                nullptr, d_out_one, nullptr,
                V, inv_t, cs.top_k, cs.top_p, cs.min_p, kSeed, kPos0 + static_cast<uint64_t>(h_depth[u]));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            int32_t ref = -1;
            GLIMMER_CUDA_CHECK(cudaMemcpy(&ref, d_out_one, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_EQ(got[u], ref,
                     std::string("tree k_verify_exp_race mismatch ") + cs.name + " node " + std::to_string(u));
        }
    }
    cudaFree(d_logits); cudaFree(d_depth); cudaFree(d_out_tree); cudaFree(d_out_one);
    std::printf("[PASS] test_tree_ze_exp_race_exactness (top_k=40 & full-vocab)\n");
}

// ============================================================================
// Test 31: End-to-end non-greedy Tree-16 (ze bit-exact, non-ze GPU, penalized)
// ============================================================================
static void test_tree_nongreedy_e2e_parity(const TempDir& tmp) {
    struct ScopedSpecMode {
        bool had = false;
        std::string prev;
        explicit ScopedSpecMode(const char* val) {
            if (const char* cur = std::getenv("GLIMMER_SPEC_MODE")) {
                had = true;
                prev = cur;
            }
#ifdef _WIN32
            _putenv_s("GLIMMER_SPEC_MODE", val ? val : "");
#else
            if (val && val[0]) setenv("GLIMMER_SPEC_MODE", val, 1);
            else unsetenv("GLIMMER_SPEC_MODE");
#endif
        }
        ~ScopedSpecMode() {
#ifdef _WIN32
            _putenv_s("GLIMMER_SPEC_MODE", had ? prev.c_str() : "");
#else
            if (had) setenv("GLIMMER_SPEC_MODE", prev.c_str(), 1);
            else unsetenv("GLIMMER_SPEC_MODE");
#endif
        }
    };

    const auto tgt_path = tmp.path / "target_tree_ng_e2e.gguf";
    const auto dft_path = tmp.path / "draft_tree_ng_e2e.gguf";
    SynthTargetSpec ts;
    ts.n_layers = 5;
    ts.n_embd = 6656;
    ts.n_ff = 256;
    ts.n_head = 32;
    ts.n_kv = 2;
    ts.head_dim = 128;
    ts.vocab = 64;
    ts.sw_win = 16;
    ts.mat_type = 1; // FP16
    write_synthetic_target_gguf(tgt_path, ts);

    SynthDraftSpec ds;
    ds.n_embd = 6656;
    ds.n_ff = 256;
    ds.n_head = 2;
    ds.n_kv = 2;
    ds.head_dim = 128;
    ds.vocab = 64;
    ds.sw_win = 16;
    ds.selector_rank = 65;
    write_synthetic_draft_gguf(dft_path, ds);

    std::vector<int32_t> prompt(20);
    for (int i = 0; i < 20; ++i) prompt[i] = (i * 5 + 3) % 50;

    SampleOptions smp{};
    smp.temperature = 0.7f;
    smp.top_k = 40;
    smp.top_p = 0.9f;
    smp.seed = 42ULL;

    // 1. GLIMMER_SPEC_MODE=ze: Tree-16 must match plain T=1 bit-for-bit across all 32 tokens.
    {
        ScopedSpecMode guard("ze");
        GlimmerEngineOptions p_opt{};
        p_opt.target_gguf = tgt_path.string();
        p_opt.max_context = 512;
        p_opt.kv_mode = KvMode::Fp16;
        p_opt.suffix_mode = 0;
        GlimmerEngine plain_eng(p_opt);
        RunStats st_p{};
        const auto ref = plain_eng.generate(prompt, 32, smp, false, st_p);

        GlimmerEngineOptions t_opt{};
        t_opt.target_gguf = tgt_path.string();
        t_opt.draft_gguf = dft_path.string();
        t_opt.max_context = 512;
        t_opt.kv_mode = KvMode::Fp16;
        t_opt.suffix_mode = 0;
        t_opt.df2_selector = 3; // Tree
        t_opt.df2_tau = 1.5f;
        t_opt.df2_beta0 = 0.5f;
        t_opt.df2_beta_deep = 0.5f;
        GlimmerEngine tree_eng(t_opt);
        RunStats st_t{};
        const auto got = tree_eng.generate(prompt, 32, smp, false, st_t);
        CHECK_EQ(static_cast<int>(got.size()), 32, "ZE Tree-16 length mismatch");
        CHECK_EQ(static_cast<int>(ref.size()), 32, "ZE plain T=1 length mismatch");
        CHECK_TRUE(got == ref, "ZE Tree-16 non-greedy mismatch vs plain T=1");
        CHECK_TRUE(st_t.drafts_offered > 0, "ZE Tree-16 must offer draft tokens");
    }

    // 2. Default non-ZE unpenalized Tree-16 (graph_raw_tree_taps + parallel GPU k_verify_exp_race).
    // 3. Penalized Tree-16 (lazy path-exact GPU k_verify_exp_race walk).
    {
        ScopedSpecMode guard("");
        GlimmerEngineOptions t_opt{};
        t_opt.target_gguf = tgt_path.string();
        t_opt.draft_gguf = dft_path.string();
        t_opt.max_context = 512;
        t_opt.kv_mode = KvMode::Fp16;
        t_opt.suffix_mode = 0;
        t_opt.df2_selector = 3; // Tree
        t_opt.df2_tau = 1.5f;
        t_opt.df2_beta0 = 0.5f;
        t_opt.df2_beta_deep = 0.5f;
        GlimmerEngine tree_eng(t_opt);

        RunStats st_ng{};
        const auto ng = tree_eng.generate(prompt, 32, smp, false, st_ng);
        CHECK_TRUE(ng.size() == 32u || (!ng.empty() && (ng.back() == ts.vocab - 1 || ng.back() == ts.vocab - 2)),
                   "Non-ZE Tree-16 unexpected early stop (got " + std::to_string(ng.size()) + ")");
        CHECK_TRUE(st_ng.drafts_offered > 0, "Non-ZE Tree-16 must offer draft tokens");
        for (int32_t t : ng) CHECK_TRUE(t >= 0 && t < ts.vocab, "Non-ZE Tree-16 token out of vocab");

        SampleOptions psmp = smp;
        psmp.penalty_repeat = 1.15f;
        psmp.penalty_last_n = 32;
        RunStats st_pen{};
        const auto pg = tree_eng.generate(prompt, 32, psmp, false, st_pen);
        CHECK_TRUE(pg.size() == 32u || (!pg.empty() && (pg.back() == ts.vocab - 1 || pg.back() == ts.vocab - 2)),
                   "Penalized Tree-16 unexpected early stop (got " + std::to_string(pg.size()) + ")");
        CHECK_TRUE(st_pen.drafts_offered > 0, "Penalized Tree-16 must offer draft tokens");
        for (int32_t t : pg) CHECK_TRUE(t >= 0 && t < ts.vocab, "Penalized Tree-16 token out of vocab");
    }
    std::printf("[PASS] test_tree_nongreedy_e2e_parity (ze exact, non-ze graphed GPU, penalized GPU)\n");
}

// ============================================================================
// Test 32: Fail-closed guard when quantized-KV tree verify misses TC split-K
// ============================================================================
static void test_tree_verify_kv_fallback_fail_closed() {
    CHECK_TRUE(tree_verify_kv_fallback_allowed(true, KvMode::Fp16),
               "FP16 fallback must remain allowed during tree verify");
    for (KvMode qmode : {KvMode::Q8_0, KvMode::Q5_0, KvMode::Q4_0, KvMode::Q4_1, KvMode::NvFp4}) {
        CHECK_TRUE(!tree_verify_kv_fallback_allowed(true, qmode),
                   "Quantized KV fallback must fail closed during tree verify");
        CHECK_TRUE(tree_verify_kv_fallback_allowed(false, qmode),
                   "Non-tree quantized KV fallback must remain allowed");
    }
    CHECK_TRUE(tree_verify_kv_fallback_allowed(false, KvMode::Fp16),
               "Non-tree FP16 fallback must remain allowed");
    // Confirm the guard trigger condition: unsupported arch / null buffers return false from launch_gqa16_splitk_tc.
    CHECK_TRUE(!fatc::launch_gqa16_splitk_tc(
                   fatc::kKvQ8_0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                   16, 32, 2, 128, 0, 128, true, 1.0f, 8, 7, 0),
               "launch_gqa16_splitk_tc must return false on unsupported arch / null inputs");
    std::printf("[PASS] test_tree_verify_kv_fallback_fail_closed\n");
}

} // namespace

static void test_split_s1_rs_parity() {
    constexpr int n_head = 32, n_kv = 2, head_dim = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    struct Case { int T, pos0, sw_win, kv_cap, splits; };
    const Case cases[] = {
        {1,  37,   0, 256,  8},
        {2,  13,   0, 256, 32},
        {5,  67,   0, 256,  8},
        {8, 263, 128, 256, 16},
        {16, 290, 128, 256, 32},
    };

    std::mt19937 rng(0x12a5717u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (const Case& c : cases) {
        std::vector<float> h_q(static_cast<size_t>(c.T) * n_head * head_dim);
        std::vector<float> h_pf_k(static_cast<size_t>(c.pos0) * n_kv * head_dim);
        std::vector<float> h_pf_v(static_cast<size_t>(c.pos0) * n_kv * head_dim);
        std::vector<float> h_k(static_cast<size_t>(c.T) * n_kv * head_dim);
        std::vector<float> h_v(static_cast<size_t>(c.T) * n_kv * head_dim);
        std::vector<float> h_qn(head_dim, 1.0f), h_kn(head_dim, 1.0f);
        for (float& x : h_q) x = dist(rng);
        for (float& x : h_pf_k) x = dist(rng);
        for (float& x : h_pf_v) x = dist(rng);
        for (float& x : h_k) x = dist(rng);
        for (float& x : h_v) x = dist(rng);

        DeviceBuf<float> d_q(h_q.size()), d_pf_k(h_pf_k.size()), d_pf_v(h_pf_v.size());
        DeviceBuf<float> d_k(h_k.size()), d_v(h_v.size()), d_qn(head_dim), d_kn(head_dim);
        DeviceBuf<float> d_po(static_cast<size_t>(c.T) * n_head * c.splits * head_dim);
        DeviceBuf<float> d_pm(static_cast<size_t>(c.T) * n_head * c.splits);
        DeviceBuf<float> d_pl(static_cast<size_t>(c.T) * n_head * c.splits);
        DeviceBuf<float> d_ref(static_cast<size_t>(c.T) * n_head * head_dim);
        DeviceBuf<float> d_rs(static_cast<size_t>(c.T) * n_head * head_dim);
        DeviceBuf<int> d_pos(1);
        d_q.upload(h_q); d_pf_k.upload(h_pf_k); d_pf_v.upload(h_pf_v);
        d_k.upload(h_k); d_v.upload(h_v); d_qn.upload(h_qn); d_kn.upload(h_kn);
        const int zero_pos = 0;
        const dim3 g1(static_cast<unsigned>(n_kv), static_cast<unsigned>((c.T + 1) / 2), static_cast<unsigned>(c.splits));
        const dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(c.T));

        auto verify_close = [&](const std::vector<float>& a, const std::vector<float>& b, const char* tag) {
            double max_abs = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                CHECK_TRUE(std::isfinite(b[i]), std::string(tag) + " non-finite output");
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
            }
            CHECK_TRUE(max_abs < 5e-5, std::string(tag) + " max_abs=" + std::to_string(max_abs));
        };

        {
            const size_t kv_bytes = static_cast<size_t>(c.kv_cap) * kern::kv8_stride(n_kv, head_dim);
            DeviceBuf<int8_t> ck(kv_bytes), cv(kv_bytes);
            ck.zero(); cv.zero();
            d_pos.upload(&zero_pos, 1);
            kern::k_qk_norm_rope_kv8<<<dim3(n_kv, c.pos0), head_dim / 2>>>(
                nullptr, d_pf_k.ptr, d_pf_v.ptr, d_qn.ptr, d_kn.ptr,
                ck.ptr, cv.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, c.kv_cap);
            d_pos.upload(&c.pos0, 1);
            kern::k_qk_norm_rope_kv8<<<dim3(n_head + n_kv, c.T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr,
                ck.ptr, cv.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, c.kv_cap);
            d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_ref.poison_nan();
            kern::k_gqa_attention_q8_split_s1<2, false><<<g1, 256>>>(
                d_q.ptr, ck.ptr, cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                d_pos.ptr, c.T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, c.splits);
            kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(d_po.ptr, d_pm.ptr, d_pl.ptr, d_ref.ptr, n_head, head_dim, c.splits);
            d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_rs.poison_nan();
            kern::k_gqa_attention_q8_split_s1_rs<false><<<g1, 256>>>(
                d_q.ptr, ck.ptr, cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                d_pos.ptr, c.T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, c.splits);
            kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(d_po.ptr, d_pm.ptr, d_pl.ptr, d_rs.ptr, n_head, head_dim, c.splits);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            verify_close(d_ref.download(), d_rs.download(), "q8_split_s1_rs");
        }
        {
            const size_t kv_elems = static_cast<size_t>(c.kv_cap) * n_kv * head_dim;
            DeviceBuf<__half> ck(kv_elems), cv(kv_elems);
            ck.zero(); cv.zero();
            d_q.upload(h_q); d_k.upload(h_k);
            d_pos.upload(&zero_pos, 1);
            kern::k_qk_norm_rope_kv<<<dim3(n_kv, c.pos0), head_dim / 2>>>(
                nullptr, d_pf_k.ptr, d_pf_v.ptr, d_qn.ptr, d_kn.ptr,
                ck.ptr, cv.ptr, d_pos.ptr, c.kv_cap, n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, c.kv_cap);
            d_pos.upload(&c.pos0, 1);
            kern::k_qk_norm_rope_kv<<<dim3(n_head + n_kv, c.T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr,
                ck.ptr, cv.ptr, d_pos.ptr, c.kv_cap, n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, c.kv_cap);
            d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_ref.poison_nan();
            kern::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256>>>(
                d_q.ptr, ck.ptr, cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                d_pos.ptr, c.T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, c.splits);
            kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(d_po.ptr, d_pm.ptr, d_pl.ptr, d_ref.ptr, n_head, head_dim, c.splits);
            d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan(); d_rs.poison_nan();
            kern::k_gqa_attention_fp16_split_s1_rs<false><<<g1, 256>>>(
                d_q.ptr, ck.ptr, cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                d_pos.ptr, c.T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, c.splits);
            kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(d_po.ptr, d_pm.ptr, d_pl.ptr, d_rs.ptr, n_head, head_dim, c.splits);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            verify_close(d_ref.download(), d_rs.download(), "fp16_split_s1_rs");
        }
    }
    std::printf("[PASS] test_split_s1_rs_parity (Q8_0 + FP16, T=1/2/5/8/16, empty splits + SWA wraparound)\n");
}

static void test_phase_c_nvfp4_fast_sm120(const cudaDeviceProp& prop) {
    if (!nvfp4fast::available(prop.major, prop.minor)) {
        std::printf("[SKIP] test_phase_c_nvfp4_fast_sm120 (requires Blackwell sm_120a/121a + CUDA 12.8+)\n");
        return;
    }
    SplitMix64 rng(0x4F4FA570120ULL);
    constexpr int K = 2048; // >= 2048 exercises both direct & Split-K paths!
    constexpr int N = 128;
    constexpr int Tmax = 32;
    const float w_scale = 0.37f;

    auto make_prepacked = [&](int k_dim, int n_dim, std::vector<float>& w_f32_out,
                              DeviceBuf<uint8_t>& d_fp4, DeviceBuf<uint8_t>& d_sf, int& kb16_pad_out) {
        auto w_raw = make_valid_quant_bytes(40, k_dim, n_dim, rng);
        // Keep UE4M3 scales small so SwiGLU(g)*u stays finite & well-conditioned.
        for (size_t off = 0; off < w_raw.size(); off += 36u) {
            for (int b = 0; b < 4; ++b) {
                const __nv_fp8_e4m3 s(rng.uniform(0.05f, 0.25f));
                w_raw[off + static_cast<size_t>(b)] = s.__x;
            }
        }
        w_f32_out = cpu_dequant_mat_all(40, w_raw, n_dim, k_dim);
        for (float& v : w_f32_out) v *= w_scale;
        kb16_pad_out = ((k_dim >> 4) + 3) & ~3;
        const size_t fp4_b = nvfp4lt::detail::align256(static_cast<size_t>(n_dim) * static_cast<size_t>(k_dim >> 1));
        const size_t sf_b = nvfp4lt::detail::align256(static_cast<size_t>((n_dim + 127) & ~127) * static_cast<size_t>(kb16_pad_out));
        d_fp4 = DeviceBuf<uint8_t>(fp4_b);
        d_sf = DeviceBuf<uint8_t>(sf_b);
        DeviceBuf<uint8_t> d_raw(w_raw.size());
        d_raw.upload(w_raw);
        CHECK_TRUE(nvfp4lt::repack_nvfp4_tile_to_lt(d_raw.ptr, 0, n_dim, k_dim, d_fp4.ptr, d_sf.ptr, nullptr),
                   "repack_nvfp4_tile_to_lt failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    };

    auto check_cos_rel = [&](const std::vector<float>& ref, const std::vector<float>& got,
                             double min_cos, double max_nrmse, const char* tag) {
        CHECK_EQ(ref.size(), got.size(), std::string(tag) + " size mismatch");
        double dot = 0.0, na = 0.0, nb = 0.0, sq = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(got[i]), std::string(tag) + " non-finite output");
            const double a = ref[i], b = got[i];
            dot += a * b; na += a * a; nb += b * b; sq += (a - b) * (a - b);
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const double nrmse = std::sqrt(sq / (na + 1e-12));
        CHECK_TRUE(cos_sim >= min_cos && nrmse <= max_nrmse,
                   std::string(tag) + " cos=" + std::to_string(cos_sim) + " nrmse=" + std::to_string(nrmse));
    };

    std::vector<float> h_x(Tmax * K);
    for (float& v : h_x) v = rng.uniform(-1.5f, 1.5f);
    DeviceBuf<float> d_x(h_x.size());
    d_x.upload(h_x);
    DeviceBuf<uint8_t> d_act48(nvfp4fast::act48_bytes(Tmax, K));
    CHECK_TRUE(nvfp4fast::quant_f32_to_act48(d_x.ptr, Tmax, K, d_act48.ptr, nullptr), "quant_f32_to_act48 failed");
    DeviceBuf<kern::Q81BlockRaw> d_q8(Tmax * (K / 32));
    glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, Tmax, nullptr);
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> w0_f, w1_f, w2_f, w3_f;
    DeviceBuf<uint8_t> w0_fp4, w0_sf, w1_fp4, w1_sf, w2_fp4, w2_sf, w3_fp4, w3_sf;
    int kb_pad = 0;
    make_prepacked(K, N, w0_f, w0_fp4, w0_sf, kb_pad);
    make_prepacked(K, 64, w1_f, w1_fp4, w1_sf, kb_pad);
    make_prepacked(K, 64, w2_f, w2_fp4, w2_sf, kb_pad);
    make_prepacked(K, N, w3_f, w3_fp4, w3_sf, kb_pad);

    DeviceBuf<float> d_y0(Tmax * N), d_y1(Tmax * 64), d_y2(Tmax * 64), d_y3(Tmax * N);
    DeviceBuf<float> d_part(8 * Tmax * N);

    // 1. Single-matrix TC (direct & Split-K) across T = 4, 8, 16, 32
    for (int T : {4, 8, 16, 32}) {
        std::vector<float> ref(static_cast<size_t>(T) * N, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += static_cast<double>(h_x[t * K + k]) * w0_f[r * K + k];
                ref[t * N + r] = static_cast<float>(s);
            }
        }
        d_y0.poison_nan();
        CHECK_TRUE(nvfp4fast::launch_nvfp4_tc_small_t(
                       w0_fp4.ptr, w0_sf.ptr, kb_pad, w_scale, d_act48.ptr, d_y0.ptr,
                       nullptr, 0u, K, N, T, prop.multiProcessorCount, nullptr),
                   "launch_nvfp4_tc_small_t direct failed T=" + std::to_string(T));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        auto got_dir = d_y0.download();
        got_dir.resize(ref.size());
        check_cos_rel(ref, got_dir, 0.990, 0.14, "nvfp4_tc_direct");

        d_y0.poison_nan();
        CHECK_TRUE(nvfp4fast::launch_nvfp4_tc_small_t(
                       w0_fp4.ptr, w0_sf.ptr, kb_pad, w_scale, d_act48.ptr, d_y0.ptr,
                       d_part.ptr, d_part.count, K, N, T, prop.multiProcessorCount, nullptr),
                   "launch_nvfp4_tc_small_t splitk failed T=" + std::to_string(T));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        auto got_sk = d_y0.download();
        got_sk.resize(ref.size());
        check_cos_rel(ref, got_sk, 0.990, 0.14, "nvfp4_tc_splitk");
        check_cos_rel(got_dir, got_sk, 0.999999, 1e-4, "nvfp4_tc_direct_vs_splitk");
    }

    // 2. Fused 4-matrix Q+K+V+Gate TC (T=4, 16) + Fused GEMV (T=1, 3)
    for (int T : {4, 16}) {
        d_y0.poison_nan(); d_y1.poison_nan(); d_y2.poison_nan(); d_y3.poison_nan();
        CHECK_TRUE(nvfp4fast::launch_nvfp4_tc_multi_qkvg(
                       w0_fp4.ptr, w0_sf.ptr, w_scale, d_y0.ptr, N,
                       w1_fp4.ptr, w1_sf.ptr, w_scale, d_y1.ptr, 64,
                       w2_fp4.ptr, w2_sf.ptr, w_scale, d_y2.ptr, 64,
                       w3_fp4.ptr, w3_sf.ptr, w_scale, d_y3.ptr, N,
                       kb_pad, d_act48.ptr, K, T, nullptr),
                   "launch_nvfp4_tc_multi_qkvg failed T=" + std::to_string(T));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ref3(static_cast<size_t>(T) * N, 0.0f);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += static_cast<double>(h_x[t * K + k]) * w3_f[r * K + k];
                ref3[t * N + r] = static_cast<float>(s);
            }
        auto got3 = d_y3.download(); got3.resize(ref3.size());
        check_cos_rel(ref3, got3, 0.990, 0.14, "nvfp4_tc_multi_qkvg");
    }
    for (int T : {1, 3}) {
        d_y0.poison_nan(); d_y1.poison_nan(); d_y2.poison_nan(); d_y3.poison_nan();
        CHECK_TRUE(nvfp4fast::launch_nvfp4_gemv_multi_q8_1(
                       w0_fp4.ptr, w0_sf.ptr, w_scale, d_y0.ptr, N,
                       w1_fp4.ptr, w1_sf.ptr, w_scale, d_y1.ptr, 64,
                       w2_fp4.ptr, w2_sf.ptr, w_scale, d_y2.ptr, 64,
                       w3_fp4.ptr, w3_sf.ptr, w_scale, d_y3.ptr, N,
                       kb_pad, d_q8.ptr, K, T, nullptr),
                   "launch_nvfp4_gemv_multi_q8_1 failed T=" + std::to_string(T));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ref1(static_cast<size_t>(T) * 64, 0.0f);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < 64; ++r) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += static_cast<double>(h_x[t * K + k]) * w1_f[r * K + k];
                ref1[t * 64 + r] = static_cast<float>(s);
            }
        auto got1 = d_y1.download(); got1.resize(ref1.size());
        check_cos_rel(ref1, got1, 0.998, 0.05, "nvfp4_gemv_multi_q8_1");
    }

    // 3. Fused FFN Gate+Up -> SwiGLU -> ActBlk48 -> Down (T = 4, 16)
    std::vector<float> wd_f;
    DeviceBuf<uint8_t> wd_fp4, wd_sf;
    int kb_pad_dn = 0;
    make_prepacked(N, 64, wd_f, wd_fp4, wd_sf, kb_pad_dn);
    DeviceBuf<uint8_t> d_mid48(nvfp4fast::act48_bytes(Tmax, N));
    DeviceBuf<float> d_dn(Tmax * 64);
    for (int T : {4, 16}) {
        d_dn.poison_nan();
        CHECK_TRUE(nvfp4fast::launch_nvfp4_tc_ffn_gu_act48(
                       w0_fp4.ptr, w0_sf.ptr, w_scale, w3_fp4.ptr, w3_sf.ptr, w_scale,
                       kb_pad, d_act48.ptr, d_mid48.ptr, K, N, T, nullptr),
                   "launch_nvfp4_tc_ffn_gu_act48 failed");
        CHECK_TRUE(nvfp4fast::launch_nvfp4_tc_small_t(
                       wd_fp4.ptr, wd_sf.ptr, kb_pad_dn, w_scale, d_mid48.ptr, d_dn.ptr,
                       nullptr, 0u, N, 64, T, prop.multiProcessorCount, nullptr),
                   "launch_nvfp4_tc_small_t ffn_down failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ref_dn(static_cast<size_t>(T) * 64, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::vector<float> mid(N);
            for (int r = 0; r < N; ++r) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < K; ++k) {
                    g += static_cast<double>(h_x[t * K + k]) * w0_f[r * K + k];
                    u += static_cast<double>(h_x[t * K + k]) * w3_f[r * K + k];
                }
                mid[r] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
            }
            for (int r = 0; r < 64; ++r) {
                double s = 0.0;
                for (int k = 0; k < N; ++k) s += static_cast<double>(mid[k]) * wd_f[r * N + k];
                ref_dn[t * 64 + r] = static_cast<float>(s);
            }
        }
        auto got_dn = d_dn.download(); got_dn.resize(ref_dn.size());
        check_cos_rel(ref_dn, got_dn, 0.960, 0.30, "nvfp4_tc_ffn_gu_down");
    }
    std::printf("[PASS] test_phase_c_nvfp4_fast_sm120 (T=1..32 direct, Split-K, QKVG, FFN->ActBlk48->Down)\n");
}

static void test_phase_c_tiled_ext_and_prefill(const cudaDeviceProp& prop) {
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        std::printf("[SKIP] test_phase_c_tiled_ext_and_prefill (requires SM75+)\n");
        return;
    }
    SplitMix64 rng(0x71ED102026ULL);
    constexpr int K = 512;
    constexpr int N = 64;
    constexpr int Tmax = 64;

    std::vector<float> h_x(Tmax * K);
    for (float& v : h_x) v = rng.uniform(-0.8f, 0.8f);
    DeviceBuf<float> d_x(h_x.size());
    d_x.upload(h_x);
    DeviceBuf<kern::Q81BlockRaw> d_q8(Tmax * (K / 32));
    glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, Tmax, nullptr);
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_xq_f32 = cpu_dequant_q8_1_mat(d_q8.download(), Tmax, K);

    DeviceBuf<float> d_y0(Tmax * N), d_y1(Tmax * N), d_y2(Tmax * N), d_part(8 * Tmax * N);
    DeviceBuf<__half> d_f16(N * K);
    DeviceBuf<__nv_bfloat16> d_bf16(N * K);
    DeviceBuf<__nv_fp8_e4m3> d_fp8(N * K);
    DeviceBuf<kern::Q81BlockRaw> d_ffn_q8(Tmax * (N / 32));

    auto check_max_err = [&](const std::vector<float>& ref, const std::vector<float>& got,
                             double tol, const std::string& tag) {
        CHECK_EQ(ref.size(), got.size(), tag + " size mismatch");
        double max_e = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(got[i]), tag + " non-finite");
            max_e = std::max(max_e, std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i])));
        }
        CHECK_TRUE(max_e <= tol, tag + " max_err=" + std::to_string(max_e) + " tol=" + std::to_string(tol));
    };

    // Part 1: All 5 new zero-VRAM tiled formats (Q5_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS) + Q6_K + Q4_K fused FFN/QKVG/NVFP4
    const int kExtQtypes[] = {12, 13, 21, 18, 22, 17, 14};
    for (int qt : kExtQtypes) {
        const int kind = tiled_ext::any_tiled_kind_for_qtype(qt);
        CHECK_TRUE(tiled_ext::is_any_inplace_tiled(kind), "any_tiled_kind_for_qtype invalid qt=" + std::to_string(qt));
        auto w0_raw = make_valid_quant_bytes(qt, K, N, rng);
        auto w1_raw = make_valid_quant_bytes(qt, K, N, rng);
        auto w2_raw = make_valid_quant_bytes(qt, K, N, rng);
        // Clamp superblock fp16 scale d so FP8-E4M3 (w_scale=32) & SwiGLU stay inside finite range.
        const size_t blk_b = tiled_ext::any_tiled_chunk_bytes(kind) / 16u;
        const size_t d_off = (qt == 14) ? 208u : 0u;
        auto clamp_d = [&](std::vector<uint8_t>& buf) {
            for (size_t off = 0; off < buf.size(); off += blk_b) {
                const __half hh = __float2half(rng.uniform(0.002f, 0.015f));
                uint16_t u16 = 0; std::memcpy(&u16, &hh, 2);
                std::memcpy(buf.data() + off + d_off, &u16, 2);
                if (qt == 12 || qt == 13) {
                    const __half hm = __float2half(rng.uniform(0.001f, 0.008f));
                    uint16_t m16 = 0; std::memcpy(&m16, &hm, 2);
                    std::memcpy(buf.data() + off + 2u, &m16, 2);
                }
            }
        };
        clamp_d(w0_raw); clamp_d(w1_raw); clamp_d(w2_raw);

        const auto w0_f = cpu_dequant_mat_all(qt, w0_raw, N, K);
        const auto w1_f = cpu_dequant_mat_all(qt, w1_raw, N, K);
        const auto w2_f = cpu_dequant_mat_all(qt, w2_raw, N, K);
        const size_t tbytes = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8) * tiled_ext::any_tiled_chunk_bytes(kind);
        CHECK_EQ(tbytes, w0_raw.size(), "zero-byte invariant violated qt=" + std::to_string(qt));

        DeviceBuf<uint8_t> d_r0(w0_raw.size()), d_r1(w1_raw.size()), d_r2(w2_raw.size());
        DeviceBuf<uint8_t> d_t0(tbytes), d_t1(tbytes), d_t2(tbytes);
        d_r0.upload(w0_raw); d_r1.upload(w1_raw); d_r2.upload(w2_raw);
        auto do_repack = [&](const void* src, void* dst) {
            return tiled86::is_inplace_tiled(kind)
                ? tiled86::launch_repack_to_tiled(kind, src, dst, K, N, nullptr)
                : tiled_ext::repack_ext_to_tiled(kind, src, dst, K, N, nullptr);
        };
        CHECK_TRUE(do_repack(d_r0.ptr, d_t0.ptr) && do_repack(d_r1.ptr, d_t1.ptr) && do_repack(d_r2.ptr, d_t2.ptr),
                   "repack failed qt=" + std::to_string(qt));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

        // 1a. Prefill FP16 / BF16 / FP8-E4M3 dequant parity (FP8 E4M3 requires SM89+)
        const bool has_fp8 = (prop.major > 8 || (prop.major == 8 && prop.minor >= 9));
        CHECK_TRUE(tiled_pf::launch_dequant_any_tiled_fp16(kind, d_t0.ptr, d_f16.ptr, 0, N, K, nullptr), "deq fp16 failed");
        CHECK_TRUE(tiled_pf::launch_dequant_any_tiled_bf16(kind, d_t0.ptr, d_bf16.ptr, 0, N, K, nullptr), "deq bf16 failed");
        if (has_fp8) {
            CHECK_TRUE(tiled_pf::launch_dequant_any_tiled_fp8_e4m3(kind, d_t0.ptr, d_fp8.ptr, 0, N, K, 32.0f, nullptr), "deq fp8 failed");
        }
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto h_f16 = d_f16.download();
        const auto h_bf16 = d_bf16.download();
        const auto h_fp8 = has_fp8 ? d_fp8.download() : std::vector<__nv_fp8_e4m3>{};
        double max_f16 = 0.0, max_bf16 = 0.0, max_fp8 = 0.0;
        for (size_t i = 0; i < w0_f.size(); ++i) {
            max_f16  = std::max(max_f16,  std::fabs(static_cast<double>(__half2float(h_f16[i])) - static_cast<double>(__half2float(__float2half(w0_f[i])))));
            max_bf16 = std::max(max_bf16, std::fabs(static_cast<double>(__bfloat162float(h_bf16[i])) - static_cast<double>(__bfloat162float(__float2bfloat16(w0_f[i])))));
            if (has_fp8) {
                const float exp_fp8 = static_cast<float>(__nv_fp8_e4m3(w0_f[i] * 32.0f));
                max_fp8  = std::max(max_fp8,  std::fabs(static_cast<double>(static_cast<float>(h_fp8[i])) - static_cast<double>(exp_fp8)));
            }
        }
        CHECK_TRUE(max_f16 <= 2e-3 && max_bf16 <= 5e-3 && (!has_fp8 || max_fp8 <= 0.25),
                   "tiled_pf dequant mismatch qt=" + std::to_string(qt) +
                   " f16=" + std::to_string(max_f16) + " bf16=" + std::to_string(max_bf16) + " fp8=" + std::to_string(max_fp8));

        // 1b. T=1, 3 GEMV & T=4, 16 TC parity vs exact Q8_1 x W FP64 reference
        auto cpu_gemm_q8 = [&](const std::vector<float>& w_f, int T) {
            std::vector<float> ref(static_cast<size_t>(T) * N, 0.0f);
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < N; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += static_cast<double>(h_xq_f32[t * K + k]) * w_f[r * K + k];
                    ref[t * N + r] = static_cast<float>(s);
                }
            return ref;
        };

        if (tiled_ext::is_ext_inplace_tiled(kind)) {
            for (int T : {1, 3}) {
                d_y0.poison_nan();
                CHECK_TRUE(tiled_ext::launch_ext_tiled_gemv(kind, d_t0.ptr, d_q8.ptr, d_y0.ptr, K, N, T, nullptr),
                           "launch_ext_tiled_gemv failed qt=" + std::to_string(qt));
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto got = d_y0.download(); got.resize(static_cast<size_t>(T) * N);
                check_max_err(cpu_gemm_q8(w0_f, T), got, 0.05, "ext_gemv_qt" + std::to_string(qt));
            }
            for (int T : {4, 16}) {
                d_y0.poison_nan();
                CHECK_TRUE(tiled_ext::launch_ext_tiled_tc(kind, d_t0.ptr, d_q8.ptr, d_y0.ptr, d_part.ptr, d_part.count,
                                                          K, N, T, prop.multiProcessorCount, nullptr),
                           "launch_ext_tiled_tc failed qt=" + std::to_string(qt));
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto got = d_y0.download(); got.resize(static_cast<size_t>(T) * N);
                check_max_err(cpu_gemm_q8(w0_f, T), got, 0.05, "ext_tc_qt" + std::to_string(qt));
            }
        }

        // 1c. Fused Multi QKVG TC (T=4, 16, 24)
        for (int T : {4, 16, 24}) {
            d_y0.poison_nan(); d_y1.poison_nan(); d_y2.poison_nan();
            CHECK_TRUE(tiled_ext::launch_any_tiled_multi_tc(
                           kind, d_t0.ptr, d_y0.ptr, N, d_t1.ptr, d_y1.ptr, N,
                           d_t2.ptr, d_y2.ptr, N, nullptr, nullptr, 0,
                           d_q8.ptr, K, T, nullptr),
                       "launch_any_tiled_multi_tc failed qt=" + std::to_string(qt));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            auto g0 = d_y0.download(); g0.resize(static_cast<size_t>(T) * N);
            auto g2 = d_y2.download(); g2.resize(static_cast<size_t>(T) * N);
            check_max_err(cpu_gemm_q8(w0_f, T), g0, 0.05, "ext_multi_0_qt" + std::to_string(qt));
            check_max_err(cpu_gemm_q8(w2_f, T), g2, 0.05, "ext_multi_2_qt" + std::to_string(qt));
        }

        // 1d. Fused FFN Gate+Up -> SwiGLU -> Q8_1 (T=4, 16, 24, plus Q6_K T=1,3 GEMV!)
        for (int T : {4, 16, 24}) {
            CHECK_TRUE(tiled_ext::launch_any_tiled_ffn_gu_tc(kind, d_t0.ptr, d_t1.ptr, d_q8.ptr, d_ffn_q8.ptr, K, N, T, nullptr),
                       "launch_any_tiled_ffn_gu_tc failed qt=" + std::to_string(qt));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto got_mid = cpu_dequant_q8_1_mat(d_ffn_q8.download(), T, N);
            const auto ref_g = cpu_gemm_q8(w0_f, T);
            const auto ref_u = cpu_gemm_q8(w1_f, T);
            std::vector<float> ref_mid(static_cast<size_t>(T) * N);
            double amax_ref = 1e-6;
            for (size_t i = 0; i < ref_mid.size(); ++i) {
                ref_mid[i] = (ref_g[i] / (1.0f + std::exp(-ref_g[i]))) * ref_u[i];
                amax_ref = std::max(amax_ref, std::fabs(static_cast<double>(ref_mid[i])));
            }
            check_max_err(ref_mid, got_mid, 0.03 * amax_ref + 0.05, "ext_ffn_gu_qt" + std::to_string(qt));
        }
        if (kind == tiled86::kQ6K) {
            for (int T : {1, 3}) {
                CHECK_TRUE(tiled_ext::launch_q6k_tiled_ffn_gu_gemv(
                               d_t0.ptr, d_t1.ptr, d_q8.ptr, d_y0.ptr, d_ffn_q8.ptr, K, N, T, true, nullptr),
                           "launch_q6k_tiled_ffn_gu_gemv failed");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto got_mid = cpu_dequant_q8_1_mat(d_ffn_q8.download(), T, N);
                const auto ref_g = cpu_gemm_q8(w0_f, T);
                const auto ref_u = cpu_gemm_q8(w1_f, T);
                std::vector<float> ref_mid(static_cast<size_t>(T) * N);
                double amax_ref = 1e-6;
                for (size_t i = 0; i < ref_mid.size(); ++i) {
                    ref_mid[i] = (ref_g[i] / (1.0f + std::exp(-ref_g[i]))) * ref_u[i];
                    amax_ref = std::max(amax_ref, std::fabs(static_cast<double>(ref_mid[i])));
                }
                check_max_err(ref_mid, got_mid, 0.03 * amax_ref + 0.05, "q6k_ffn_gu_gemv");
            }
        }

        // 1e. Blackwell MXFP8 & NVFP4-LT direct tiled prefill GEMM (T=19 unaligned tail + T=64)
        if (mxfp8::available(prop.major, prop.minor) && nvfp4lt::available(prop.major, prop.minor)) {
            cublasLtHandle_t lt = nullptr;
            CHECK_TRUE(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
            mxfp8::MxFp8PlanCache mx_cache;
            nvfp4lt::NvFp4PlanCache nv_cache;
            DeviceBuf<uint8_t> d_lt_ws(8u << 20), d_pool(32u << 20), d_a_fp8(Tmax * K), d_a_sf(1u << 20);
            for (int T : {19, 64}) {
                std::vector<float> ref(static_cast<size_t>(T) * N, 0.0f);
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < N; ++r) {
                        double s = 0.0;
                        for (int k = 0; k < K; ++k) s += static_cast<double>(h_x[t * K + k]) * w0_f[r * K + k];
                        ref[t * N + r] = static_cast<float>(s);
                    }
                mxfp8::quant_f32_to_mxfp8(d_x.ptr, T, K, d_a_fp8.ptr, d_a_sf.ptr, nullptr);
                d_y0.poison_nan();
                CHECK_TRUE(tiled_pf::run_tiled_mxfp8_gemm(
                               mx_cache, lt, d_lt_ws.ptr, d_lt_ws.count, kind, d_t0.ptr,
                               d_a_fp8.ptr, d_a_sf.ptr, d_y0.ptr, T, N, K,
                               d_pool.ptr, 16u << 20, nullptr, d_pool.count),
                           "run_tiled_mxfp8_gemm failed qt=" + std::to_string(qt));
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto got_mx = d_y0.download(); got_mx.resize(ref.size());
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    CHECK_TRUE(std::isfinite(got_mx[i]), "tiled mxfp8 non-finite");
                    dot += static_cast<double>(ref[i]) * got_mx[i];
                    na += static_cast<double>(ref[i]) * ref[i];
                    nb += static_cast<double>(got_mx[i]) * got_mx[i];
                }
                CHECK_TRUE(dot / (std::sqrt(na * nb) + 1e-12) >= 0.995,
                           "run_tiled_mxfp8_gemm cos too low qt=" + std::to_string(qt));

                CHECK_TRUE(nvfp4lt::quant_f32_to_nvfp4_lt(d_x.ptr, T, K, d_a_fp8.ptr, d_a_sf.ptr, nullptr), "quant nvfp4_lt failed");
                d_y0.poison_nan();
                CHECK_TRUE(tiled_pf::run_tiled_nvfp4_gemm(
                               nv_cache, lt, d_lt_ws.ptr, d_lt_ws.count, kind, d_t0.ptr,
                               d_a_fp8.ptr, d_a_sf.ptr, d_y0.ptr, T, N, K,
                               d_pool.ptr, 16u << 20, nullptr, nullptr, d_pool.count),
                           "run_tiled_nvfp4_gemm failed qt=" + std::to_string(qt));
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto got_nv = d_y0.download(); got_nv.resize(ref.size());
                dot = 0.0; na = 0.0; nb = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    CHECK_TRUE(std::isfinite(got_nv[i]), "tiled nvfp4 non-finite");
                    dot += static_cast<double>(ref[i]) * got_nv[i];
                    na += static_cast<double>(ref[i]) * ref[i];
                    nb += static_cast<double>(got_nv[i]) * got_nv[i];
                }
                CHECK_TRUE(dot / (std::sqrt(na * nb) + 1e-12) >= 0.980,
                           "run_tiled_nvfp4_gemm cos too low qt=" + std::to_string(qt));
                if (qt == 12) {
                    d_y1.poison_nan();
                    CHECK_TRUE(nvfp4lt::run_tiled_gemm(
                                   nv_cache, lt, d_lt_ws.ptr, d_lt_ws.count, qt, d_r0.ptr, 1.0f,
                                   d_a_fp8.ptr, d_a_sf.ptr, d_y1.ptr, T, N, K,
                                   d_pool.ptr, 16u << 20, nullptr, nullptr, d_pool.count),
                               "nvfp4lt::run_tiled_gemm ref failed qt=12");
                    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                    auto got_nv_ref = d_y1.download(); got_nv_ref.resize(ref.size());
                    double nv_diff = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        nv_diff = std::max(nv_diff, std::fabs(static_cast<double>(got_nv[i]) - static_cast<double>(got_nv_ref[i])));
                    }
                    CHECK_TRUE(nv_diff == 0.0, "Q4_K tiled_nvfp4 vs untiled_nvfp4 must be bit-exact!");
                }
            }
            mx_cache.clear();
            nv_cache.clear();
            cublasLtDestroy(lt);
        }
    }
    // Part 2: Ada/SM89+ NVFP4 (qtype=40) FP8 prefill dequant with tiny per-tensor scale (e.g. Unsloth 7.5e-5).
    if (prop.major > 8 || (prop.major == 8 && prop.minor >= 9)) {
        const auto nv_raw = make_valid_quant_bytes(40, K, N, rng);
        const auto nv_unscaled = cpu_dequant_mat_all(40, nv_raw, N, K);
        constexpr float kTensorScale = 7.5e-5f;
        constexpr float kWScale = 32.0f;
        DeviceBuf<uint8_t> d_nv(nv_raw.size());
        d_nv.upload(nv_raw);
        CHECK_TRUE(glimmer_dequant_tile_fp8_e4m3(40, d_nv.ptr, reinterpret_cast<uint8_t*>(d_fp8.ptr), nullptr, 0, N, K, kWScale * kTensorScale, nullptr),
                   "nvfp4 fp8 scaled dequant failed");
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto h_nv_fp8 = d_fp8.download();
        double max_e = 0.0;
        int sat_cnt = 0;
        for (size_t i = 0; i < nv_unscaled.size(); ++i) {
            const float got_w = static_cast<float>(h_nv_fp8[i]) / kWScale;
            const float exp_w = static_cast<float>(__nv_fp8_e4m3(nv_unscaled[i] * kTensorScale * kWScale)) / kWScale;
            if (std::fabs(static_cast<float>(h_nv_fp8[i])) >= 447.5f) ++sat_cnt;
            max_e = std::max(max_e, std::fabs(static_cast<double>(got_w) - static_cast<double>(exp_w)));
        }
        CHECK_TRUE(max_e <= 1e-3 && sat_cnt == 0,
                   "nvfp4 fp8 scaled dequant mismatch max_e=" + std::to_string(max_e) + " sat=" + std::to_string(sat_cnt));
    }

    std::printf("[PASS] test_phase_c_tiled_ext_and_prefill (Q5_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, Q6_K + NVFP4 FP8 scale: GEMV/TC/Multi/FFN/FP16/BF16/FP8/MXFP8/NVFP4)\n");
}

static void test_rank1_adapter_parity(const TempDir& tmp) {
    SplitMix64 rng(0xBADC0FFE12629ULL);
    // 1. Direct k_rank1_add exactness (both plain and inline sigmoid(attn_gate))
    constexpr int T = 7, K = 384, N = 256;
    constexpr float scale = 1.75f;
    std::vector<float> hx(T * K), hg(T * K), hv(K), hu(N), hy0(T * N);
    for (float& v : hx) v = rng.uniform(-1.0f, 1.0f);
    for (float& v : hg) v = rng.uniform(-2.0f, 2.0f);
    for (float& v : hv) v = rng.uniform(-0.5f, 0.5f);
    for (float& v : hu) v = rng.uniform(-0.5f, 0.5f);
    for (float& v : hy0) v = rng.uniform(-1.0f, 1.0f);

    DeviceBuf<float> dx(hx.size()), dg(hg.size()), dv(hv.size()), du(hu.size()), dy(hy0.size());
    dx.upload(hx); dg.upload(hg); dv.upload(hv); du.upload(hu);
    rank1::Rank1Op op{};
    op.d_v = dv.ptr; op.d_u = du.ptr; op.K = K; op.N = N; op.dev = 0; op.scale = scale;

    for (bool use_gate : {false, true}) {
        dy.upload(hy0);
        rank1::launch_rank1_add(dx.ptr, use_gate ? dg.ptr : nullptr, dy.ptr, op, T, nullptr);
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = dy.download();
        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            double dot = 0.0;
            for (int k = 0; k < K; ++k) {
                double xk = hx[t * K + k];
                if (use_gate) xk *= 1.0 / (1.0 + std::exp(-static_cast<double>(hg[t * K + k])));
                dot += xk * static_cast<double>(hv[k]);
            }
            const double c = dot * static_cast<double>(scale);
            for (int n = 0; n < N; ++n) {
                const double ref = static_cast<double>(hy0[t * N + n]) + c * static_cast<double>(hu[n]);
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[t * N + n]) - ref));
            }
        }
        CHECK_TRUE(max_err < 2e-5, std::string("k_rank1_add mismatch gate=") + (use_gate ? "1" : "0") +
                   " err=" + std::to_string(max_err));
    }

    // 2. Safetensors + adapter_config.json E2E loader + bit-exact scale=0.0 parity vs base engine
    const auto tgt_path = tmp.path / "target_rank1.gguf";
    SynthTargetSpec ts;
    ts.n_layers = 4; ts.n_embd = 256; ts.n_ff = 512; ts.n_head = 2; ts.n_kv = 2; ts.head_dim = 128; ts.vocab = 64;
    write_synthetic_target_gguf(tgt_path, ts);

    const auto adir = tmp.path / "rank1_adapter";
    std::filesystem::create_directories(adir);
    {
        std::ofstream cf(adir / "adapter_config.json");
        cf << "{\"r\": 1, \"lora_alpha\": 2.0}\n";
    }
    const int q_dim = ts.n_head * ts.head_dim; // 256
    std::vector<float> a_g(ts.n_embd), b_g(q_dim), a_o(q_dim), b_o(ts.n_embd);
    for (float& v : a_g) v = rng.uniform(-0.8f, 0.8f);
    for (float& v : b_g) v = rng.uniform(-0.8f, 0.8f);
    for (float& v : a_o) v = rng.uniform(-0.8f, 0.8f);
    for (float& v : b_o) v = rng.uniform(-0.8f, 0.8f);
    auto to_bf16_bytes = [](const std::vector<float>& src) {
        std::vector<uint8_t> out(src.size() * 2u);
        for (size_t i = 0; i < src.size(); ++i) {
            uint32_t bits = 0; std::memcpy(&bits, &src[i], 4);
            uint16_t b16 = static_cast<uint16_t>(bits >> 16);
            std::memcpy(out.data() + i * 2u, &b16, 2);
        }
        return out;
    };
    const auto bg_a = to_bf16_bytes(a_g), bg_b = to_bf16_bytes(b_g);
    const auto bo_a = to_bf16_bytes(a_o), bo_b = to_bf16_bytes(b_o);
    const uint64_t o0 = 0;
    const uint64_t o1 = o0 + bg_a.size();
    const uint64_t o2 = o1 + bg_b.size();
    const uint64_t o3 = o2 + bo_a.size();
    const uint64_t o4 = o3 + bo_b.size();
    std::ostringstream hdr;
    hdr << "{\"base_model.model.model.layers.1.self_attn.gate_proj.lora_A.weight\":{\"dtype\":\"BF16\",\"shape\":[1,"
        << ts.n_embd << "],\"data_offsets\":[" << o0 << "," << o1 << "]},"
        << "\"base_model.model.model.layers.1.self_attn.gate_proj.lora_B.weight\":{\"dtype\":\"BF16\",\"shape\":["
        << q_dim << ",1],\"data_offsets\":[" << o1 << "," << o2 << "]},"
        << "\"base_model.model.model.layers.2.self_attn.o_proj.lora_A.weight\":{\"dtype\":\"BF16\",\"shape\":[1,"
        << q_dim << "],\"data_offsets\":[" << o2 << "," << o3 << "]},"
        << "\"base_model.model.model.layers.2.self_attn.o_proj.lora_B.weight\":{\"dtype\":\"BF16\",\"shape\":["
        << ts.n_embd << ",1],\"data_offsets\":[" << o3 << "," << o4 << "]}}";
    const std::string hs = hdr.str();
    const uint64_t hlen = hs.size();
    {
        std::ofstream sf(adir / "adapter_model.safetensors", std::ios::binary);
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write(hs.data(), static_cast<std::streamsize>(hs.size()));
        sf.write(reinterpret_cast<const char*>(bg_a.data()), static_cast<std::streamsize>(bg_a.size()));
        sf.write(reinterpret_cast<const char*>(bg_b.data()), static_cast<std::streamsize>(bg_b.size()));
        sf.write(reinterpret_cast<const char*>(bo_a.data()), static_cast<std::streamsize>(bo_a.size()));
        sf.write(reinterpret_cast<const char*>(bo_b.data()), static_cast<std::streamsize>(bo_b.size()));
    }

    std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29};
    SampleOptions smp{};
    GlimmerEngineOptions bopt{}; bopt.target_gguf = tgt_path.string(); bopt.max_context = 128; bopt.kv_mode = KvMode::Fp16;
    GlimmerEngine eng_base(bopt);
    RunStats st0{};
    const auto tok_base = eng_base.generate(prompt, 16, smp, false, st0);

    GlimmerEngineOptions zopt = bopt; zopt.rank1_adapter_path = adir.string(); zopt.rank1_scale = 0.0f;
    GlimmerEngine eng_zero(zopt);
    RunStats st1{};
    const auto tok_zero = eng_zero.generate(prompt, 16, smp, false, st1);
    CHECK_TRUE(tok_zero == tok_base, "rank1_scale=0.0 must match base bit-for-bit");

    GlimmerEngineOptions aopt = bopt; aopt.rank1_adapter_path = adir.string(); aopt.rank1_scale = 5.0f;
    GlimmerEngine eng_act(aopt);
    RunStats st2{};
    const auto tok_act = eng_act.generate(prompt, 16, smp, false, st2);
    CHECK_TRUE(!tok_act.empty(), "rank1 active generation produced empty output");
    for (int32_t t : tok_act) CHECK_TRUE(t >= 0 && t < ts.vocab, "rank1 active token out of vocab");
    std::printf("[PASS] test_rank1_adapter_parity (k_rank1_add plain+gated <2e-5, BF16 safetensors, scale=0 bit-exact)\n");
}

static void test_pascal_sm61_dp4a_parity() {
    SplitMix64 rng(0x61602026ULL);
    constexpr int K = 512;
    constexpr int N = 72; // non-multiple of 16 to test row-tail guards
    const int qtypes[] = {8, 12, 14, 21, 18, 22, 17};
    const int ts[] = {1, 3, 4, 8, 16};

    std::vector<float> h_x(static_cast<size_t>(32) * K);
    for (float& v : h_x) v = rng.uniform(-1.2f, 1.2f);
    DeviceBuf<float> d_x(h_x.size());
    d_x.upload(h_x);
    DeviceBuf<uint8_t> d_q8(static_cast<size_t>(32) * (K / 32) * 36u);
    glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, 32, 0);
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

    double worst_rel = 0.0;
    for (int qt : qtypes) {
        const auto raw_w = make_valid_quant_bytes(qt, K, N, rng);
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        const size_t rb = raw_w.size() / static_cast<size_t>(N);
        for (int r = 0; r < N; ++r) {
            CHECK_TRUE(strata::glimmer::dequant_row(qt, raw_w.data() + static_cast<size_t>(r) * rb,
                                          w_f32.data() + static_cast<size_t>(r) * K, K),
                       "dequant_row_to_f32 failed for pascal qt=" + std::to_string(qt));
        }
        DeviceBuf<uint8_t> d_w(raw_w.size());
        d_w.upload(raw_w);
        for (int T : ts) {
            DeviceBuf<float> d_y(static_cast<size_t>(T) * N);
            CHECK_TRUE(pascal61::launch_pascal_dp4a_proj(qt, d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, 0),
                       "launch_pascal_dp4a_proj failed qt=" + std::to_string(qt) + " T=" + std::to_string(T));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto got = d_y.download();
            double max_abs = 0.0, max_ref = 1e-6;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(w_f32[static_cast<size_t>(r) * K + k]) *
                               static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
                    }
                    const float g = got[static_cast<size_t>(t) * N + r];
                    CHECK_TRUE(std::isfinite(g), "non-finite pascal_dp4a output");
                    max_abs = std::max(max_abs, std::abs(static_cast<double>(g) - acc));
                    max_ref = std::max(max_ref, std::abs(acc));
                }
            }
            const double rel = max_abs / max_ref;
            worst_rel = std::max(worst_rel, rel);
            CHECK_TRUE(rel < 0.05,
                       "pascal_dp4a parity mismatch qt=" + std::to_string(qt) +
                       " T=" + std::to_string(T) + " rel=" + std::to_string(rel));
        }
    }

    // Verify Pascal sm_61 INT8 DP4A prefill helper (T = 32) across Q4_K, Q6_K, IQ3_S, NVFP4.
    cublasHandle_t cb = nullptr;
    CHECK_TRUE(cublasCreate(&cb) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
    DeviceBuf<int8_t> d_xi8(static_cast<size_t>(32) * K);
    DeviceBuf<uint8_t> d_pool(16ull * 1024u * 1024u);
    DeviceBuf<float> d_ws(16384u + 32768u);
    DeviceBuf<float> d_y32(static_cast<size_t>(32) * N);
    for (int qt : {12, 14, 21, 40}) {
        const auto raw_w = make_valid_quant_bytes(qt, K, N, rng);
        const float nv_s = (qt == 40) ? 0.65f : 1.0f;
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        const size_t rb = raw_w.size() / static_cast<size_t>(N);
        for (int r = 0; r < N; ++r) {
            CHECK_TRUE(strata::glimmer::dequant_row(qt, raw_w.data() + static_cast<size_t>(r) * rb,
                                          w_f32.data() + static_cast<size_t>(r) * K, K),
                       "dequant failed");
            if (nv_s != 1.0f) {
                for (int k = 0; k < K; ++k) w_f32[static_cast<size_t>(r) * K + k] *= nv_s;
            }
        }
        DeviceBuf<uint8_t> d_w(raw_w.size());
        d_w.upload(raw_w);
        bool x_ready = false;
        CHECK_TRUE(pascal61::run_pascal_sm61_i8_prefill(
                       cb, qt, d_w.ptr, nv_s, d_x.ptr, d_xi8.ptr, x_ready, d_y32.ptr,
                       32, N, K, d_pool.ptr, 16ull * 1024u * 1024u, d_ws.ptr,
                       (16384u + 32768u) * sizeof(float), 0),
                   "run_pascal_sm61_i8_prefill failed qt=" + std::to_string(qt));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_y32.download();
        double max_abs = 0.0, max_ref = 1e-6;
        for (int t = 0; t < 32; ++t) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(w_f32[static_cast<size_t>(r) * K + k]) *
                           static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
                }
                const float g = got[static_cast<size_t>(t) * N + r];
                CHECK_TRUE(std::isfinite(g), "non-finite pascal i8 prefill output");
                max_abs = std::max(max_abs, std::abs(static_cast<double>(g) - acc));
                max_ref = std::max(max_ref, std::abs(acc));
            }
        }
        CHECK_TRUE((max_abs / max_ref) < 0.08,
                   "pascal i8 prefill parity mismatch qt=" + std::to_string(qt) +
                   " rel=" + std::to_string(max_abs / max_ref));
    }
    cublasDestroy(cb);
    std::printf("[PASS] test_pascal_sm61_dp4a_parity (7 quants T=1..16 + INT8 prefill T=32, worst_rel=%.5f)\n",
                worst_rel);
}

static void test_volta_sm70_i8h_and_hmma_parity(const cudaDeviceProp& prop) {
    if (prop.major != 7 || prop.minor != 0 || !volta70::has_sm70_device_code(0)) {
        CHECK_TRUE(!volta70::has_sm70_device_code(0) || (prop.major == 7 && prop.minor == 0),
                   "has_sm70_device_code must return false on non-Volta GPUs");
        std::printf("[SKIP] test_volta_sm70_i8h_and_hmma_parity (requires sm_70 device + sm_70 CUBIN)\n");
        return;
    }
    SplitMix64 rng(0x70702026ULL);
    constexpr int K = 512;
    constexpr int N = 144; // non-multiple of 128 to exercise tail guards
    const int qtypes[] = {8, 12, 13, 14, 40};

    std::vector<float> h_x(static_cast<size_t>(64) * K);
    for (float& v : h_x) v = rng.uniform(-1.0f, 1.0f);
    DeviceBuf<float> d_x(h_x.size());
    d_x.upload(h_x);
    DeviceBuf<uint8_t> d_q8(static_cast<size_t>(16) * (K / 32) * 36u);
    glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, 16, 0);
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

    double worst_rel_m884 = 0.0;
    double worst_rel_4p8c = 0.0;
    for (int qt : qtypes) {
        const auto raw_w = make_valid_quant_bytes(qt, K, N, rng);
        const float nv_s = (qt == 40) ? 0.37f : 1.0f;
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        const size_t rb = raw_w.size() / static_cast<size_t>(N);
        for (int r = 0; r < N; ++r) {
            CHECK_TRUE(strata::glimmer::dequant_row(qt, raw_w.data() + static_cast<size_t>(r) * rb,
                                          w_f32.data() + static_cast<size_t>(r) * K, K),
                       "dequant failed for volta qt=" + std::to_string(qt));
            if (nv_s != 1.0f) {
                for (int k = 0; k < K; ++k) w_f32[static_cast<size_t>(r) * K + k] *= nv_s;
            }
        }
        DeviceBuf<uint8_t> d_w(raw_w.size());
        d_w.upload(raw_w);
        for (int T : {4, 8, 16}) {
            DeviceBuf<float> d_y(static_cast<size_t>(T) * N);
            CHECK_TRUE(volta70::launch_volta_i8h_m884(0, qt, d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, nv_s, 0),
                       "launch_volta_i8h_m884 failed qt=" + std::to_string(qt));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto got = d_y.download();
            double max_abs = 0.0, max_ref = 1e-6;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(w_f32[static_cast<size_t>(r) * K + k]) *
                               static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
                    }
                    const float g = got[static_cast<size_t>(t) * N + r];
                    CHECK_TRUE(std::isfinite(g), "non-finite volta m884 output");
                    max_abs = std::max(max_abs, std::abs(static_cast<double>(g) - acc));
                    max_ref = std::max(max_ref, std::abs(acc));
                }
            }
            const double rel = max_abs / max_ref;
            worst_rel_m884 = std::max(worst_rel_m884, rel);
            CHECK_TRUE(rel < 0.05,
                       "volta m884 parity mismatch qt=" + std::to_string(qt) + " rel=" + std::to_string(rel));
        }
        if (volta70::hmma4p8c_ready(0)) {
            for (int T : {32, 64}) {
                DeviceBuf<float> d_y(static_cast<size_t>(T) * N);
                CHECK_TRUE(volta70::launch_volta_hmma_4p8c(0, qt, d_w.ptr, d_x.ptr, d_y.ptr, K, N, T, nv_s, 0),
                           "launch_volta_hmma_4p8c failed qt=" + std::to_string(qt));
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto got = d_y.download();
                double max_abs = 0.0, max_ref = 1e-6;
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < N; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < K; ++k) {
                            acc += static_cast<double>(w_f32[static_cast<size_t>(r) * K + k]) *
                                   static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
                        }
                        const float g = got[static_cast<size_t>(t) * N + r];
                        CHECK_TRUE(std::isfinite(g), "non-finite volta 4p8c output");
                        max_abs = std::max(max_abs, std::abs(static_cast<double>(g) - acc));
                        max_ref = std::max(max_ref, std::abs(acc));
                    }
                }
                const double rel = max_abs / max_ref;
                worst_rel_4p8c = std::max(worst_rel_4p8c, rel);
                CHECK_TRUE(rel < 0.03,
                           "volta 4p8c parity mismatch qt=" + std::to_string(qt) + " rel=" + std::to_string(rel));
            }
        }
    }
    std::printf("[PASS] test_volta_sm70_i8h_and_hmma_parity (m884 worst_rel=%.5f, 4p8c worst_rel=%.5f)\n",
                worst_rel_m884, worst_rel_4p8c);
}

static void test_turing_sm75_imma_and_prefill_parity(const cudaDeviceProp& prop) {
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        std::printf("[SKIP] test_turing_sm75_imma_and_prefill_parity (requires sm_75+)\n");
        return;
    }
    SplitMix64 rng(0x75752026ULL);
    constexpr int K = 512;
    constexpr int N = 72;
    std::vector<float> h_x(static_cast<size_t>(32) * K);
    for (float& v : h_x) v = rng.uniform(-1.1f, 1.1f);
    DeviceBuf<float> d_x(h_x.size());
    d_x.upload(h_x);
    DeviceBuf<uint8_t> d_q8(static_cast<size_t>(32) * (K / 32) * 36u);
    glimmer_quantize_q8_1(d_x.ptr, d_q8.ptr, K, 32, 0);
    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

    double worst_rel = 0.0;
    for (int qt : {8, 40}) {
        const auto raw_w = make_valid_quant_bytes(qt, K, N, rng);
        const float nv_s = (qt == 40) ? 0.42f : 1.0f;
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        const size_t rb = raw_w.size() / static_cast<size_t>(N);
        for (int r = 0; r < N; ++r) {
            CHECK_TRUE(strata::glimmer::dequant_row(qt, raw_w.data() + static_cast<size_t>(r) * rb,
                                          w_f32.data() + static_cast<size_t>(r) * K, K),
                       "dequant failed");
            if (nv_s != 1.0f) {
                for (int k = 0; k < K; ++k) w_f32[static_cast<size_t>(r) * K + k] *= nv_s;
            }
        }
        DeviceBuf<uint8_t> d_w(raw_w.size());
        d_w.upload(raw_w);
        for (int T : {4, 8, 16, 32}) {
            DeviceBuf<float> d_y(static_cast<size_t>(T) * N);
            CHECK_TRUE(turing75::launch_turing_imma_verify(qt, d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, nv_s, 0),
                       "launch_turing_imma_verify failed qt=" + std::to_string(qt) + " T=" + std::to_string(T));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto got = d_y.download();
            double max_abs = 0.0, max_ref = 1e-6;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(w_f32[static_cast<size_t>(r) * K + k]) *
                               static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
                    }
                    const float g = got[static_cast<size_t>(t) * N + r];
                    CHECK_TRUE(std::isfinite(g), "non-finite turing imma output");
                    max_abs = std::max(max_abs, std::abs(static_cast<double>(g) - acc));
                    max_ref = std::max(max_ref, std::abs(acc));
                }
            }
            const double rel = max_abs / max_ref;
            worst_rel = std::max(worst_rel, rel);
            CHECK_TRUE(rel < 0.05,
                       "turing imma parity mismatch qt=" + std::to_string(qt) + " rel=" + std::to_string(rel));
        }
    }

    // Verify Turing INT8 IMMA prefill helper (T=32).
    cublasHandle_t cb = nullptr;
    CHECK_TRUE(cublasCreate(&cb) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
    DeviceBuf<int8_t> d_xi8(static_cast<size_t>(32) * K);
    DeviceBuf<uint8_t> d_pool(16ull * 1024u * 1024u);
    DeviceBuf<float> d_sx(16384u);
    DeviceBuf<float> d_sw(32768u);
    DeviceBuf<float> d_y32(static_cast<size_t>(32) * N);
    for (int qt : {12, 21, 40}) {
        const auto raw_w = make_valid_quant_bytes(qt, K, N, rng);
        const float nv_s = (qt == 40) ? 0.55f : 1.0f;
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        const size_t rb = raw_w.size() / static_cast<size_t>(N);
        for (int r = 0; r < N; ++r) {
            CHECK_TRUE(strata::glimmer::dequant_row(qt, raw_w.data() + static_cast<size_t>(r) * rb,
                                          w_f32.data() + static_cast<size_t>(r) * K, K),
                       "dequant failed");
            if (nv_s != 1.0f) {
                for (int k = 0; k < K; ++k) w_f32[static_cast<size_t>(r) * K + k] *= nv_s;
            }
        }
        DeviceBuf<uint8_t> d_w(raw_w.size());
        d_w.upload(raw_w);
        bool x_ready = false;
        auto deq_fn = [&](int row0, int tile_n, __half* dst) {
            return glimmer_dequant_tile_fp16(qt, d_w.ptr, dst, row0, tile_n, K, 0);
        };
        CHECK_TRUE(turing75::run_turing_i8_prefill(
                       cb, deq_fn, d_x.ptr, d_xi8.ptr, x_ready, d_sx.ptr, d_sw.ptr,
                       d_pool.ptr, 16ull * 1024u * 1024u, d_y32.ptr, 32, N, K, nv_s, 0),
                   "run_turing_i8_prefill failed qt=" + std::to_string(qt));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_y32.download();
        double max_abs = 0.0, max_ref = 1e-6;
        for (int t = 0; t < 32; ++t) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(w_f32[static_cast<size_t>(r) * K + k]) *
                           static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
                }
                const float g = got[static_cast<size_t>(t) * N + r];
                CHECK_TRUE(std::isfinite(g), "non-finite turing i8 prefill output");
                max_abs = std::max(max_abs, std::abs(static_cast<double>(g) - acc));
                max_ref = std::max(max_ref, std::abs(acc));
            }
        }
        CHECK_TRUE((max_abs / max_ref) < 0.08,
                   "turing i8 prefill parity mismatch qt=" + std::to_string(qt));
    }
    cublasDestroy(cb);
    std::printf("[PASS] test_turing_sm75_imma_and_prefill_parity (Q8_0+NVFP4 m8n8k16 T=4..32 + INT8 prefill, worst_rel=%.5f)\n",
                worst_rel);
}

static void test_gb10_sm121_policy_and_arch_fence() {
    // Strict per-architecture separation across all 8 NVIDIA generations.
    CHECK_TRUE(classify_cuda_arch(6, 0, 56, false)  == GlimmerArchClass::Pascal,  "sm_60 must classify as Pascal");
    CHECK_TRUE(classify_cuda_arch(6, 1, 30, false)  == GlimmerArchClass::Pascal,  "sm_61 must classify as Pascal");
    CHECK_TRUE(classify_cuda_arch(7, 0, 80, false)  == GlimmerArchClass::Volta,   "sm_70 must classify as Volta");
    CHECK_TRUE(classify_cuda_arch(7, 5, 68, false)  == GlimmerArchClass::Turing,  "sm_75 must classify as Turing");
    CHECK_TRUE(classify_cuda_arch(8, 6, 82, false)  == GlimmerArchClass::Ampere,  "sm_86 must classify as Ampere");
    CHECK_TRUE(classify_cuda_arch(8, 9, 128, false) == GlimmerArchClass::Ada,     "sm_89 must classify as Ada");
    CHECK_TRUE(classify_cuda_arch(12, 0, 48, false) == GlimmerArchClass::BwSmall, "sm_120 48 SMs must be BwSmall");
    CHECK_TRUE(classify_cuda_arch(12, 0, 170, false)== GlimmerArchClass::BwBig,   "sm_120 170 SMs must be BwBig");
    CHECK_TRUE(classify_cuda_arch(12, 1, 48, true)  == GlimmerArchClass::Gb10,    "sm_121 must be Gb10");

    // Pascal sm_60 vs sm_61 separation (sm_60 P100 must NEVER hit sm_61 INT8 DP4A prefill).
    CHECK_TRUE(pascal61::is_pascal(6, 0) && !pascal61::is_pascal_sm61(6, 0), "sm_60 must not be sm_61");
    CHECK_TRUE(pascal61::is_pascal(6, 1) &&  pascal61::is_pascal_sm61(6, 1), "sm_61 must be sm_61");
    CHECK_TRUE(!pascal61::is_pascal(7, 0), "sm_70 must not be Pascal");

    // GB10 sm_121 vs sm_120 separation.
    CHECK_TRUE(gb10::is_gb10(12, 1) && !gb10::is_gb10(12, 0), "GB10 check must separate sm_121 from sm_120");
    CHECK_TRUE(gb10::allow_inplace_tiles(12, 1) && !gb10::allow_inplace_tiles(12, 0), "GB10 inplace tile policy");
    CHECK_EQ(gb10::nvfp4_fast_max_t(12, 0), 7, "sm_120 nvfp4_fast_max_t must remain 7");
    CHECK_EQ(gb10::nvfp4_fast_max_t(12, 1), 7, "sm_121 nvfp4_fast_max_t default must be 7 (T=16 uses cuBLASLt FP4 TMA)");
    CHECK_EQ(gb10::preferred_kv_splits_t1(12, 1, 48, 2, 32), 24, "GB10 48-SM T=1 KV splits must be 24");
    CHECK_EQ(gb10::preferred_kv_splits_t1(12, 0, 170, 2, 32), 32, "sm_120 must keep fallback KV splits");
    CHECK_TRUE(!gb10::allow_cublaslt_nvfp4_prefill(12, 1), "GB10 must default cuBLASLt NVFP4 prefill OFF");
    CHECK_TRUE(gb10::allow_cublaslt_nvfp4_prefill(12, 0), "sm_120 must allow cuBLASLt NVFP4 prefill");
    // Verified zero-env silicon promotion defaults (real P40 / V100 / 2080 Ti / GB10 A/B).
    CHECK_TRUE(pascal61::pascal_dp4a_enabled() && pascal61::pascal_i8_prefill_enabled(), "Pascal DP4A + INT8 PP default ON");
    CHECK_TRUE(volta70::i8h_enabled() && !volta70::hmma4p8c_enabled(), "Volta i8h default ON, 4p8c opt-in OFF");
    CHECK_TRUE(turing75::fp16_16f_prefill_enabled() && !turing75::imma_verify_enabled(), "Turing FP16-16F PP default ON, IMMA verify opt-in OFF");
    std::printf("[PASS] test_gb10_sm121_policy_and_arch_fence (all 8 NVIDIA archs strictly separated)\n");
}

int main(int argc, char** argv) {
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (std::strncmp(argv[i], "--filter=", 9) == 0) {
            filter = argv[i] + 9;
        }
    }
    try {
        int dev_count = 0;
        const cudaError_t err = cudaGetDeviceCount(&dev_count);
        if (err == cudaErrorNoDevice || (err == cudaSuccess && dev_count <= 0)) {
            std::fprintf(stderr, "SKIP: glimmer_unit_tests requires a CUDA GPU\n");
            return 77;
        }
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[glimmer_unit_tests] cudaGetDeviceCount failed: %s\n",
                         cudaGetErrorString(err));
            return 1;
        }
        cudaDeviceProp prop{};
        GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("[glimmer_unit_tests] GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

        TempDir tmp("run");
        int ran = 0;
        auto run_if = [&](const char* name, auto&& fn) {
            if (!filter.empty() && std::string(name).find(filter) == std::string::npos) return;
            ++ran;
            fn();
        };
        run_if("test_vmm_buffer_rounding", [&]() { test_vmm_buffer_rounding(); });
        run_if("test_host_pool_physical_pinning", [&]() { test_host_pool_physical_pinning(); });
        run_if("test_image_placeholder_policy", [&]() { test_image_placeholder_policy(); });
        run_if("test_vision_cuda_parity", [&]() { test_vision_cuda_parity(); });
        run_if("test_vision_tower_parity", [&]() { test_vision_tower_parity(); });
        run_if("test_nvfp4_prefill_range_parity", [&]() { test_nvfp4_prefill_range_parity(tmp, prop); });
        run_if("test_vision_cuda_fast_q8_window_and_f16_patch", [&]() { test_vision_cuda_fast_q8_window_and_f16_patch(tmp, prop); });
        run_if("test_segmented_kv_prefill", [&]() { test_segmented_kv_prefill(prop); });
        run_if("test_gather_embed_superblock", [&]() { test_gather_embed_superblock(); });
        run_if("test_dp4a_t16_and_pp_parity", [&]() { test_dp4a_t16_and_pp_parity(prop); });
        run_if("test_kv_flash_fp32_prefill_causal_isolation", [&]() { test_kv_flash_fp32_prefill_causal_isolation(prop); });
        run_if("test_swa_causal_leak_and_wraparound", [&]() { test_swa_causal_leak_and_wraparound(tmp); });
        run_if("test_slot_cache_swap_budget", [&]() { test_slot_cache_swap_budget(tmp); });
        run_if("test_12314_multimodal_slot_cache_restore", [&]() { test_12314_multimodal_slot_cache_restore(tmp); });
        run_if("test_e7_mixed_chunked_prefill_decode_interleave", [&]() { test_e7_mixed_chunked_prefill_decode_interleave(tmp); });
        run_if("test_prefix_eviction_and_loader", [&]() { test_prefix_eviction_and_loader(tmp); });
        run_if("test_selector_and_topk16_edges", [&]() { test_selector_and_topk16_edges(); });
        run_if("test_verify_parity_with_and_without_drafts", [&]() { test_verify_parity_with_and_without_drafts(); });
        run_if("test_kernel_cpu_reference_parity", [&]() { test_kernel_cpu_reference_parity(tmp, prop); });
        run_if("test_cvec_projection", [&]() { test_cvec_projection(tmp); });
        run_if("test_all24_quants_nan_sentinel", [&]() { test_all24_quants_nan_sentinel(prop); });
        run_if("test_qad_kv_q4_1_and_nvfp4", [&]() { test_qad_kv_q4_1_and_nvfp4(prop); });
        run_if("test_host_selector_vs_gpu", [&]() { test_host_selector_vs_gpu(); });
        run_if("test_suffix_peek_commit", [&]() { test_suffix_peek_commit(); });
        run_if("test_suffix_shadow_codec_inkling2", [&]() { test_suffix_shadow_codec_inkling2(); });
        run_if("test_cpu_ffn_and_shared_kv_pool", [&]() { test_cpu_ffn_and_shared_kv_pool(tmp); });
        run_if("test_ada_sm89_kernels", [&]() { test_ada_sm89_kernels(prop); });
        run_if("test_iq_repack_r4", [&]() { test_iq_repack_r4(prop); });
        run_if("test_q4k_gm_zero_ulp", [&]() { test_q4k_gm_zero_ulp(prop); });
        run_if("test_kvq_tc_split_s1_parity", [&]() { test_kvq_tc_split_s1_parity(prop); });
        run_if("test_split_s1_rs_parity", [&]() { test_split_s1_rs_parity(); });
        run_if("test_batch_sync_consolidate_parity", [&]() { test_batch_sync_consolidate_parity(); });
        run_if("test_sm86_tiled_kernels", [&]() { test_sm86_tiled_kernels(prop); });
        run_if("test_phase_c_nvfp4_fast_sm120", [&]() { test_phase_c_nvfp4_fast_sm120(prop); });
        run_if("test_phase_c_tiled_ext_and_prefill", [&]() { test_phase_c_tiled_ext_and_prefill(prop); });
        run_if("test_sm120_wave2_tasks", [&]() { test_sm120_wave2_tasks(prop); });
        run_if("test_bellman_selector_parity_and_optimality", [&]() { test_bellman_selector_parity_and_optimality(); });
        run_if("test_tree_builder_invariants_and_parity", [&]() { test_tree_builder_invariants_and_parity(); });
        run_if("test_tree_attention_and_rope_exactness", [&]() { test_tree_attention_and_rope_exactness(tmp); });
        run_if("test_tree_kv_and_tap_compaction_parity", [&]() { test_tree_kv_and_tap_compaction_parity(tmp); });
        run_if("test_tree_compact_dev_parity", [&]() { test_tree_compact_dev_parity(); });
        run_if("test_topk16_logz_alpha_exactness", [&]() { test_topk16_logz_alpha_exactness(); });
        run_if("test_fast_lattice_tree16_parity", [&]() { test_fast_lattice_tree16_parity(); });
        run_if("test_tree_ze_exp_race_exactness", [&]() { test_tree_ze_exp_race_exactness(); });
        run_if("test_tree_nongreedy_e2e_parity", [&]() { test_tree_nongreedy_e2e_parity(tmp); });
        run_if("test_tree_verify_kv_fallback_fail_closed", [&]() { test_tree_verify_kv_fallback_fail_closed(); });
        run_if("test_rank1_adapter_parity", [&]() { test_rank1_adapter_parity(tmp); });
        run_if("test_pascal_sm61_dp4a_parity", [&]() { test_pascal_sm61_dp4a_parity(); });
        run_if("test_volta_sm70_i8h_and_hmma_parity", [&]() { test_volta_sm70_i8h_and_hmma_parity(prop); });
        run_if("test_turing_sm75_imma_and_prefill_parity", [&]() { test_turing_sm75_imma_and_prefill_parity(prop); });
        run_if("test_gb10_sm121_policy_and_arch_fence", [&]() { test_gb10_sm121_policy_and_arch_fence(); });

        if (!filter.empty() && ran == 0) {
            std::fprintf(stderr, "[glimmer_unit_tests] no tests matched --filter '%s'\n", filter.c_str());
            return 1;
        }
        std::printf("[glimmer_unit_tests] ALL %d SELECTED TESTS PASSED\n", ran);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer_unit_tests] %s\n", e.what());
        return 1;
    }
}
