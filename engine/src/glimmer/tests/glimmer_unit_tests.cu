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
#include "../glimmer_vision.hpp"
#include "../glimmer_model.hpp"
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

struct EnvRestore {
    const char* name;
    bool had = false;
    std::string val;
    explicit EnvRestore(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            val = v;
        }
    }
    ~EnvRestore() {
        if (had) {
            try { set_env_var(name, val.c_str()); } catch (...) {}
        } else {
            unset_env_var_nothrow(name);
        }
    }
};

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
    void add_f32_array(const std::string& key, const std::vector<float>& vals) {
        append_str(kv_buf_, key);
        append_u32(kv_buf_, 9);
        append_u32(kv_buf_, 6);
        append_u64(kv_buf_, vals.size());
        for (float v : vals) append_bytes(kv_buf_, &v, 4);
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
    bool short_attn_norm = false;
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
        if (l == 0 && s.short_attn_norm) {
            const auto short_h = make_vec_bytes_f32(std::max(1, s.n_embd / 2), 1.0f);
            gw.add_tensor(p + "attn_norm.weight", {static_cast<uint64_t>(std::max(1, s.n_embd / 2))}, 0, short_h);
        } else {
            gw.add_tensor(p + "attn_norm.weight", {static_cast<uint64_t>(s.n_embd)}, 0, one_h);
        }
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

        GlimmerEngine eng(p.string(), "", 1, 2560, KvMode::Fp16);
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
        RunStats st_long{}, st_evicted{};
        (void)eng.generate(long_prompt, 1, greedy, true, st_long);
        const auto out_after_evict = eng.generate(turn2, 4, greedy, true, st_evicted);
        CHECK_EQ(st_evicted.cached_tokens, 0, "Evicted target SWA prefix must reset cached_tokens to 0");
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
        GlimmerEngine eng(tgt_path.string(), dft_path.string(), 1, 2560, KvMode::Fp16);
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

        // Trigger skipped-tap draft KV floor (cached=24, chunk [24..1048) <= tap_start_pos=1084).
        std::vector<int32_t> long_p = short_p;
        long_p.resize(1100);
        for (int i = 24; i < 1100; ++i) long_p[i] = (i * 7 + 1) % 50;
        (void)eng.generate(long_p, 2, greedy, true, st_long);
        const auto gen_after_df_evict = eng.generate(short_p2, 6, greedy, true, st_evict);
        CHECK_EQ(st_evict.cached_tokens, 0, "Draft KV floor eviction must reset cached_tokens to 0");
        CHECK_TRUE(gen_after_df_evict == gen_fresh, "Post draft-eviction output must match fresh prefill");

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
    // C3: F16 selector table is converted to BF16 by load_selector_bf16() and should load cleanly.
    {
        SynthDraftSpec f16_d = ds;
        f16_d.sel_pred_type = 1; // F16 -> BF16
        const auto p = tmp.path / "good_draft_pred_f16.gguf";
        write_synthetic_draft_gguf(p, f16_d);
        GlimmerEngine e(tgt_path.string(), p.string(), 1, 256, KvMode::Fp16);
        (void)e;
    }
    {
        SynthDraftSpec f16_d = ds;
        f16_d.sel_succ_type = 1; // F16 -> BF16
        const auto p = tmp.path / "good_draft_succ_f16.gguf";
        write_synthetic_draft_gguf(p, f16_d);
        GlimmerEngine e(tgt_path.string(), p.string(), 1, 256, KvMode::Fp16);
        (void)e;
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
        const bool ok = strata::quant::dequant_row(
            strata::quant::Type::Q4_K, raw.data() + r * row_b, out.data() + static_cast<size_t>(r) * K, K);
        CHECK_TRUE(ok, "cpu_dequant_q4k_mat failed");
    }
    return out;
}

static std::vector<float> cpu_dequant_q8_0_mat(const std::vector<uint8_t>& raw, int N, int K) {
    std::vector<float> out(static_cast<size_t>(N) * K);
    const size_t row_b = static_cast<size_t>(K / 32) * 34;
    for (int r = 0; r < N; ++r) {
        const bool ok = strata::quant::dequant_row(
            strata::quant::Type::Q8_0, raw.data() + r * row_b, out.data() + static_cast<size_t>(r) * K, K);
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
    const bool has_tc16 = (prop.major >= 8);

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
        kern::launch_rmsnorm(d_x.ptr, d_w.ptr, d_y.ptr, T, H, eps, nullptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        kern::launch_residual_rmsnorm(d_res.ptr, d_br.ptr, d_pw.ptr, d_nw.ptr, d_on.ptr, T, H, eps, nullptr);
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
            const double binv = 1.0 / std::sqrt(sb / H + eps);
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

    // 6c-6e. TC16 kernels require sm_80+; skip explicitly on sm_75 while running supported suites.
    if (!has_tc16) {
        std::printf("[SKIP] tc16 kernel subtests require sm_80+ (got sm_%d%d)\n", prop.major, prop.minor);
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
        EnvRestore r_no_tc16("GLIMMER_NO_TC16");
        unset_env_var("GLIMMER_NO_TC16");
        std::vector<int32_t> out_tc16_on;
        {
            GlimmerEngine eng(p.string(), "", 1, 128, KvMode::Fp16);
            if (has_tc16) {
                CHECK_TRUE(!eng.impl_->disable_tc16, "disable_tc16 must be false when GLIMMER_NO_TC16 unset");
                CHECK_TRUE(eng.impl_->allow_tc16(eng.impl_->ws[0]),
                           "allow_tc16() must be true on sm_80+ when GLIMMER_NO_TC16 unset");
            }
            out_tc16_on = eng.generate(prompt, 4, greedy, false, st0);
        }
        set_env_var("GLIMMER_NO_TC16", "1");
        {
            GlimmerEngine::Impl impl(p.string(), "", 1, 128, KvMode::Fp16,
                                     false, 128, "", true, 0, "", 0, 0, 0);
            CHECK_TRUE(impl.disable_tc16, "GLIMMER_NO_TC16=1 must set disable_tc16");
            CHECK_TRUE(!impl.allow_tc16(impl.ws[0]), "GLIMMER_NO_TC16=1 must disable allow_tc16()");

            // ActBufFormat transitions: F16 -> BF16 -> F32 -> Q4_K(T=32, FP8/BF16) -> F16 -> Q4_K(T=8, Invalid).
            auto& w = impl.ws[0];
            constexpr int K = 256, N = 64;
            std::vector<float> h_x32(32 * K);
            for (float& v : h_x32) v = rng.uniform(-0.5f, 0.5f);
            DeviceBuf<float> d_x(32 * K), d_y(32 * N);
            d_x.upload(h_x32);

            auto make_gpu_mat = [&](uint32_t gt, const std::vector<uint8_t>& bytes, DeviceBuf<uint8_t>& db) {
                db = DeviceBuf<uint8_t>(bytes.size());
                db.upload(bytes);
                return GpuMatrix{db.ptr, static_cast<int>(gt), K, N, bytes.size(), 0};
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
            CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Bf16, "Expected ActBufFormat::Bf16");
            check_matmul_parity(f_bf16, h_x32, d_y.download(), 8, N, K, 5e-2, 2e-2, "ActBufFormat BF16");

            impl.project_inner(w, m_f32, d_x.ptr, d_y.ptr, 8, false);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Invalid, "Expected ActBufFormat::Invalid after F32");
            check_matmul_parity(f_f32, h_x32, d_y.download(), 8, N, K, 1e-4, 1e-5, "ActBufFormat F32");

            impl.project_inner(w, m_q4k, d_x.ptr, d_y.ptr, 32, false);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            if (impl.allow_sm61_dp4a(w)) {
                CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Invalid && w.q8_1_valid,
                           "Expected ActBufFormat::Invalid and q8_1_valid after Q4_K T=32 (SM61 DP4A)");
            } else {
                CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Fp8 || w.x_f16_fmt == ActBufFormat::Bf16,
                           "Expected ActBufFormat::Fp8 or Bf16 after Q4_K T=32");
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
        }
    }

    std::printf("[PASS] test_kernel_cpu_reference_parity\n");
}

static void encode_q4_0_chunk(const float* src, uint8_t* dst) {
    // 32 elements -> 18 bytes: f16 d, 16B nibbles (low = [0..15], high = [16..31]), offset +8.
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
    const float d = amax / 7.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint16_t dh = f32_to_fp16_bits(d);
    std::memcpy(dst, &dh, 2);
    for (int j = 0; j < 16; ++j) {
        int q0 = std::max(0, std::min(15, static_cast<int>(std::lrint(src[j] * id)) + 8));
        int q1 = std::max(0, std::min(15, static_cast<int>(std::lrint(src[j + 16] * id)) + 8));
        dst[2 + j] = static_cast<uint8_t>((q1 << 4) | q0);
    }
}

static std::vector<uint8_t> make_q4_0_mat(int N, int K, SplitMix64& rng, float scale,
                                          std::vector<float>& out_deq) {
    CHECK_TRUE((K % 32) == 0, "Q4_0 K must be divisible by 32");
    const int nb = K / 32;
    std::vector<uint8_t> raw(static_cast<size_t>(N) * nb * 18);
    out_deq.assign(static_cast<size_t>(N) * K, 0.0f);
    std::vector<float> row(static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) row[c] = rng.uniform(-scale, scale);
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + (static_cast<size_t>(r) * nb + b) * 18;
            encode_q4_0_chunk(row.data() + b * 32, blk);
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = fp16_bits_to_f32(dh);
            float* dr = out_deq.data() + static_cast<size_t>(r) * K + b * 32;
            for (int j = 0; j < 16; ++j) {
                dr[j]      = d * static_cast<float>(static_cast<int>(blk[2 + j] & 0x0Fu) - 8);
                dr[j + 16] = d * static_cast<float>(static_cast<int>(blk[2 + j] >> 4) - 8);
            }
        }
    }
    return raw;
}

static void encode_q4_1_chunk(const float* src, uint8_t* dst) {
    // 32 elements -> 20 bytes: f16 d, f16 m, 16B nibbles (low = [0..15], high = [16..31]).
    float mn = src[0], mx = src[0];
    for (int j = 1; j < 32; ++j) {
        mn = std::min(mn, src[j]);
        mx = std::max(mx, src[j]);
    }
    const float d = (mx - mn) / 15.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint16_t dh = f32_to_fp16_bits(d);
    const uint16_t mh = f32_to_fp16_bits(mn);
    std::memcpy(dst, &dh, 2);
    std::memcpy(dst + 2, &mh, 2);
    for (int j = 0; j < 16; ++j) {
        int q0 = std::max(0, std::min(15, static_cast<int>(std::lrint((src[j] - mn) * id))));
        int q1 = std::max(0, std::min(15, static_cast<int>(std::lrint((src[j + 16] - mn) * id))));
        dst[4 + j] = static_cast<uint8_t>((q1 << 4) | q0);
    }
}

static std::vector<uint8_t> make_q4_1_mat(int N, int K, SplitMix64& rng, float scale,
                                          std::vector<float>& out_deq) {
    CHECK_TRUE((K % 32) == 0, "Q4_1 K must be divisible by 32");
    const int nb = K / 32;
    std::vector<uint8_t> raw(static_cast<size_t>(N) * nb * 20);
    out_deq.assign(static_cast<size_t>(N) * K, 0.0f);
    std::vector<float> row(static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) row[c] = rng.uniform(-scale, scale);
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + (static_cast<size_t>(r) * nb + b) * 20;
            encode_q4_1_chunk(row.data() + b * 32, blk);
            uint16_t dh = 0, mh = 0;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d = fp16_bits_to_f32(dh);
            const float m = fp16_bits_to_f32(mh);
            float* dr = out_deq.data() + static_cast<size_t>(r) * K + b * 32;
            for (int j = 0; j < 16; ++j) {
                dr[j]      = d * static_cast<float>(blk[4 + j] & 0x0Fu) + m;
                dr[j + 16] = d * static_cast<float>(blk[4 + j] >> 4) + m;
            }
        }
    }
    return raw;
}

static std::vector<uint8_t> make_q2_k_mat(int N, int K, SplitMix64& rng, float scale,
                                          std::vector<float>& out_deq) {
    // 256 elements -> 84 bytes: 16B scales (4b sc, 4b m), 64B 2-bit quants, f16 d, f16 dmin.
    CHECK_TRUE((K % 256) == 0, "Q2_K K must be divisible by 256");
    const int nsb = K / 256;
    std::vector<uint8_t> raw(static_cast<size_t>(N) * nsb * 84, 0);
    out_deq.assign(static_cast<size_t>(N) * K, 0.0f);
    for (int r = 0; r < N; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = raw.data() + (static_cast<size_t>(r) * nsb + sb) * 84;
            const uint16_t dh = f32_to_fp16_bits(scale / 30.0f);
            const uint16_t dmh = f32_to_fp16_bits(scale / 45.0f);
            std::memcpy(blk + 80, &dh, 2);
            std::memcpy(blk + 82, &dmh, 2);
            for (int s = 0; s < 16; ++s) {
                const uint8_t sc = static_cast<uint8_t>(1 + (rng.next_u64() % 14));
                const uint8_t mn = static_cast<uint8_t>(rng.next_u64() % 15);
                blk[s] = static_cast<uint8_t>((mn << 4) | sc);
            }
            for (int i = 0; i < 64; ++i) {
                blk[16 + i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            }
            const float d = fp16_bits_to_f32(dh);
            const float dmin = fp16_bits_to_f32(dmh);
            float* dr = out_deq.data() + static_cast<size_t>(r) * K + sb * 256;
            int out_idx = 0;
            for (int n = 0; n < 2; ++n) {
                const uint8_t* qp = blk + 16 + n * 32;
                for (int j = 0; j < 4; ++j) {
                    const int shift = j * 2;
                    for (int hf = 0; hf < 2; ++hf) {
                        const uint8_t scb = blk[2 * (n * 4 + j) + hf];
                        const float sc = d * static_cast<float>(scb & 0x0Fu);
                        const float mn = dmin * static_cast<float>(scb >> 4);
                        for (int l = 0; l < 16; ++l) {
                            const uint8_t q = static_cast<uint8_t>((qp[hf * 16 + l] >> shift) & 3u);
                            dr[out_idx++] = sc * static_cast<float>(q) - mn;
                        }
                    }
                }
            }
        }
    }
    return raw;
}

static void check_vec_parity(const std::vector<float>& ref, const std::vector<float>& got,
                             size_t count, double max_abs_lim, double rmse_lim, const char* label) {
    CHECK_TRUE(count > 0 && count <= ref.size() && count <= got.size(),
               std::string(label) + ": invalid active element count");
    double max_abs = 0.0, sse = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            throw TestFailure(std::string(label) + ": non-finite value at index " + std::to_string(i));
        }
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > max_abs) max_abs = d;
        sse += d * d;
    }
    const double rmse = std::sqrt(sse / static_cast<double>(count));
    if (max_abs > max_abs_lim || rmse > rmse_lim) {
        std::ostringstream oss;
        oss << label << ": max_abs=" << max_abs << " (lim " << max_abs_lim
            << ") rmse=" << rmse << " (lim " << rmse_lim << ")";
        throw TestFailure(oss.str());
    }
}

static void test_shared_act_non_aliasing_and_coherency(const TempDir& tmp) {
    SynthTargetSpec spec;
    spec.n_layers = 2;
    spec.n_embd = 256;
    spec.n_ff = 512;
    spec.n_head = 2;
    spec.n_kv = 2;
    spec.head_dim = 128;
    spec.vocab = 256;
    spec.sw_win = 16;
    spec.mat_type = 12;
    const auto p = tmp.path / "target_shared_act.gguf";
    write_synthetic_target_gguf(p, spec);

    GlimmerEngine::Impl impl(p.string(), "", 1, 128, KvMode::Fp16,
                             false, 128, "", true, 0, "", 0, 0, 0);
    auto& w = impl.ws[0];
    const size_t q8_blocks = static_cast<size_t>(impl.kMaxChunk) * ((static_cast<size_t>(impl.max_k) + 31u) / 32u);
    const size_t act_scratch = std::max({
        q8_blocks * 36u,
        static_cast<size_t>(impl.kMaxChunk) * impl.max_k * sizeof(__half)});
    const size_t nc_img_bytes = 6u * strata::nemochonk::nc_act_img_col_bytes(impl.max_k);
    const uintptr_t act_lo = reinterpret_cast<uintptr_t>(w.q8_1);
    const uintptr_t act_hi = act_lo + act_scratch;
    const uintptr_t img_lo = reinterpret_cast<uintptr_t>(w.nc_act_img);
    const uintptr_t img_hi = img_lo + nc_img_bytes;
    CHECK_TRUE(w.nc_act_img != nullptr && w.x_f16 != nullptr && w.q8_1 != nullptr,
               "workspace activation buffers must be allocated");
    CHECK_TRUE(reinterpret_cast<void*>(w.nc_act_img) != reinterpret_cast<void*>(w.x_f16),
               "w.nc_act_img must not alias w.x_f16");
    CHECK_TRUE(reinterpret_cast<void*>(w.nc_act_img) != w.q8_1,
               "w.nc_act_img must not alias w.q8_1");
    CHECK_TRUE(img_hi <= act_lo || act_hi <= img_lo,
               "w.nc_act_img byte range must be disjoint from shared_act");

    SplitMix64 rng(0xABCD1234ULL);
    constexpr int K = 256, N = 64;
    std::vector<float> f_q4_0, f_q4_1, f_q2k;
    const auto b_q4_0 = make_q4_0_mat(N, K, rng, 0.25f, f_q4_0);
    const auto b_q4_1 = make_q4_1_mat(N, K, rng, 0.25f, f_q4_1);
    const auto b_q2k  = make_q2_k_mat(N, K, rng, 0.25f, f_q2k);
    const auto b_q4k  = make_matrix_bytes(12, K, N, rng, 0.15f);
    const auto b_f16  = make_matrix_bytes(1, K, N, rng, 0.10f);
    const auto f_q4k  = cpu_dequant_q4k_mat(b_q4k, N, K);
    std::vector<float> f_f16(K * N);
    for (int i = 0; i < K * N; ++i) {
        uint16_t u16 = 0;
        std::memcpy(&u16, b_f16.data() + i * 2, 2);
        f_f16[i] = fp16_bits_to_f32(u16);
    }

    auto upload_mat = [&](int gt, const std::vector<uint8_t>& bytes, DeviceBuf<uint8_t>& db) {
        db = DeviceBuf<uint8_t>(bytes.size());
        db.upload(bytes);
        return GpuMatrix{db.ptr, gt, K, N, bytes.size(), 0};
    };
    DeviceBuf<uint8_t> db_q4_0, db_q4_1, db_q2k, db_q4k, db_f16;
    const GpuMatrix m_q4_0 = upload_mat(2, b_q4_0, db_q4_0);
    const GpuMatrix m_q4_1 = upload_mat(3, b_q4_1, db_q4_1);
    const GpuMatrix m_q2k  = upload_mat(10, b_q2k, db_q2k);
    const GpuMatrix m_q4k  = upload_mat(12, b_q4k, db_q4k);
    const GpuMatrix m_f16  = upload_mat(1, b_f16, db_f16);

    std::vector<float> h_x32(32 * K);
    for (float& v : h_x32) v = rng.uniform(-0.8f, 0.8f);
    DeviceBuf<float> d_x(32 * K), d_y(32 * N);
    d_x.upload(h_x32);

    const size_t saved_deq_elems = impl.ws[0].nc_deq_elems;
    std::unique_ptr<GlimmerEngine::Impl> impl_off_holder;
    {
        EnvRestore r_no_tc16("GLIMMER_NO_TC16");
        set_env_var("GLIMMER_NO_TC16", "1");
        impl_off_holder = std::make_unique<GlimmerEngine::Impl>(
            p.string(), "", 1, 128, KvMode::Fp16, false, 128, "", true, 0, "", 0, 0, 0);
    }
    auto& impl_off = *impl_off_holder;
    auto& w_off = impl_off.ws[0];
    const size_t saved_off_deq_elems = w_off.nc_deq_elems;

    // Exercise Q4_0, Q4_1, and Q2_K across T=1, 6, 32 (including DP4A 6-row loop at T=32).
    for (int T : {1, 6, 32}) {
        d_y.poison_nan();
        impl.project_inner(w, m_q4_0, d_x.ptr, d_y.ptr, T, false);
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        if (T > 6) {
            CHECK_TRUE(!w.nc_img_valid, "T>6 DP4A must leave w.nc_img_valid false");
            CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Bf16, "T=32 Q4_0 DP4A must set Bf16");
            CHECK_TRUE(!w.q8_1_valid, "T=32 Q4_0 DP4A must invalidate q8_1");
        }
        check_matmul_parity(f_q4_0, h_x32, d_y.download(), T, N, K, 0.35, 0.05,
                            (std::string("Q4_0 T=") + std::to_string(T)).c_str());

        d_y.poison_nan();
        impl.project_inner(w, m_q4_1, d_x.ptr, d_y.ptr, T, false);
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        CHECK_TRUE(w.x_f16_fmt == ActBufFormat::Bf16, "Q4_1 DP4A must hold Bf16");
        CHECK_TRUE(!w.q8_1_valid, "Q4_1 DP4A must invalidate q8_1");
        CHECK_TRUE(T <= 6 ? w.nc_img_valid : !w.nc_img_valid, "Q4_1 nc_img_valid mismatch");
        check_matmul_parity(f_q4_1, h_x32, d_y.download(), T, N, K, 0.35, 0.05,
                            (std::string("Q4_1 T=") + std::to_string(T)).c_str());

        // Force Q2_K down the DP4A path at all T (NO_TC16 + deq_elems=0 for T=32).
        if (T > 16) w_off.nc_deq_elems = 0;
        d_y.poison_nan();
        impl_off.project_inner(w_off, m_q2k, d_x.ptr, d_y.ptr, T, false);
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w_off.stream));
        w_off.nc_deq_elems = saved_off_deq_elems;
        CHECK_TRUE(w_off.x_f16_fmt == ActBufFormat::Bf16, "Q2_K DP4A must hold Bf16");
        CHECK_TRUE(!w_off.q8_1_valid, "Q2_K DP4A must invalidate q8_1");
        check_matmul_parity(f_q2k, h_x32, d_y.download(), T, N, K, 0.35, 0.05,
                            (std::string("Q2_K DP4A T=") + std::to_string(T)).c_str());
    }
    (void)saved_deq_elems;

    // Mixed-quant sibling coherency with reuse_q8_1 = true at T=6.
    impl_off.project_inner(w_off, m_q4_0, d_x.ptr, d_y.ptr, 6, false);
    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w_off.stream));
    CHECK_TRUE(w_off.q8_1_valid && w_off.x_f16_fmt == ActBufFormat::Invalid, "Q4_0 T=6 must populate q8_1 and invalidate x_f16");
    check_matmul_parity(f_q4_0, h_x32, d_y.download(), 6, N, K, 0.35, 0.05, "sibling Q4_0 T=6");

    impl_off.project_inner(w_off, m_q4_1, d_x.ptr, d_y.ptr, 6, true);
    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w_off.stream));
    CHECK_TRUE(w_off.x_f16_fmt == ActBufFormat::Bf16 && !w_off.q8_1_valid && w_off.nc_img_valid,
               "sibling Q4_1 must invalidate q8_1 and set Bf16 + nc_img_valid");
    check_matmul_parity(f_q4_1, h_x32, d_y.download(), 6, N, K, 0.35, 0.05, "sibling Q4_1 T=6");

    impl_off.project_inner(w_off, m_q2k, d_x.ptr, d_y.ptr, 6, true);
    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w_off.stream));
    CHECK_TRUE(w_off.x_f16_fmt == ActBufFormat::Bf16 && !w_off.q8_1_valid && w_off.nc_img_valid,
               "sibling Q2_K reuse must preserve Bf16 + nc_img_valid");
    check_matmul_parity(f_q2k, h_x32, d_y.download(), 6, N, K, 0.35, 0.05, "sibling Q2_K T=6");

    impl_off.project_inner(w_off, m_q4k, d_x.ptr, d_y.ptr, 6, true);
    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w_off.stream));
    CHECK_TRUE(w_off.q8_1_valid && w_off.x_f16_fmt == ActBufFormat::Invalid,
               "sibling Q4_K must populate q8_1 and invalidate x_f16");
    check_matmul_parity(f_q4k, h_x32, d_y.download(), 6, N, K, 0.35, 0.05, "sibling Q4_K T=6");

    impl_off.project_inner(w_off, m_q4_1, d_x.ptr, d_y.ptr, 6, true);
    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w_off.stream));
    CHECK_TRUE(!w_off.q8_1_valid && w_off.x_f16_fmt == ActBufFormat::Bf16,
               "sibling Q4_1 after Q4_K must re-write Bf16 and invalidate q8_1");
    check_matmul_parity(f_q4_1, h_x32, d_y.download(), 6, N, K, 0.35, 0.05, "sibling Q4_1 after Q4_K");

    impl_off.project_inner(w_off, m_f16, d_x.ptr, d_y.ptr, 6, true);
    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w_off.stream));
    CHECK_TRUE(!w_off.q8_1_valid && w_off.x_f16_fmt == ActBufFormat::Fp16,
               "sibling F16 must invalidate q8_1 and set Fp16");
    check_matmul_parity(f_f16, h_x32, d_y.download(), 6, N, K, 0.02, 0.005, "sibling F16 T=6");

    std::printf("[PASS] test_shared_act_non_aliasing_and_coherency\n");
}

static void test_will_consume_q8_1_and_epilogue_parity(const TempDir& tmp, const cudaDeviceProp& prop) {
    SynthTargetSpec spec;
    spec.n_layers = 2;
    spec.n_embd = 256;
    spec.n_ff = 512;
    spec.n_head = 2;
    spec.n_kv = 2;
    spec.head_dim = 128;
    spec.vocab = 256;
    spec.sw_win = 16;
    spec.mat_type = 12;
    const auto p = tmp.path / "target_epilogue.gguf";
    write_synthetic_target_gguf(p, spec);

    GlimmerEngine::Impl impl(p.string(), "", 1, 128, KvMode::Fp16,
                             false, 128, "", true, 0, "", 0, 0, 0);
    const bool has_tc16 = (prop.major >= 8);
    constexpr int K = 256, N = 64;

    alignas(16) uint8_t aligned_dummy[16]{};
    auto mk_dummy = [&](int gt, int k_val = 256, void* ptr = nullptr) {
        return GpuMatrix{ptr ? ptr : aligned_dummy, gt, k_val, N, 0, 0};
    };
    std::unique_ptr<GlimmerEngine::Impl> impl_off_holder;
    {
        EnvRestore r_no_tc16("GLIMMER_NO_TC16");
        set_env_var("GLIMMER_NO_TC16", "1");
        impl_off_holder = std::make_unique<GlimmerEngine::Impl>(
            p.string(), "", 1, 128, KvMode::Fp16, false, 128, "", true, 0, "", 0, 0, 0);
    }
    auto& impl_off = *impl_off_holder;

    for (bool no_tc16 : {false, true}) {
        auto& im = no_tc16 ? impl_off : impl;
        auto& wi = im.ws[0];
        const bool tc16_on = has_tc16 && !no_tc16;
        for (int T : {1, 3, 4, 16}) {
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(12), T), true, "Q4_K must consume Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(8), T), true, "Q8_0 must consume Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(10), T), (tc16_on && T >= 4), "Q2_K aligned will_consume_q8_1 mismatch");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(29), T), (tc16_on && T >= 4), "IQ1_M aligned will_consume_q8_1 mismatch");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(10, 224), T), false, "Q2_K unaligned K must not claim Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(29, 224), T), false, "IQ1_M unaligned K must not claim Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(29, K, aligned_dummy + 1), T), false, "IQ1_M unaligned ptr must not claim Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(20), T), false, "IQ4_NL must not claim Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(3), T), false, "Q4_1 must not consume Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(1), T), false, "F16 must not consume Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(30), T), false, "BF16 must not consume Q8_1");
            CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(0), T), false, "F32 must not consume Q8_1");
        }
        CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(12), 0), false, "T=0 must not consume Q8_1");
        CHECK_EQ(im.will_consume_q8_1(wi, mk_dummy(12), 17), false, "T=17 must not consume Q8_1");
    }

    SplitMix64 rng(0x55AA33CCULL);
    std::vector<float> f_q2k, f_q4_1;
    const auto b_q4k  = make_matrix_bytes(12, K, N, rng, 0.15f);
    const auto b_q8_0 = make_matrix_bytes(8, K, N, rng, 0.15f);
    const auto b_q2k  = make_q2_k_mat(N, K, rng, 0.25f, f_q2k);
    const auto b_q4_1 = make_q4_1_mat(N, K, rng, 0.25f, f_q4_1);
    const auto b_f16  = make_matrix_bytes(1, K, N, rng, 0.10f);
    const auto b_bf16 = make_matrix_bytes(30, K, N, rng, 0.10f);
    const auto f_q4k  = cpu_dequant_q4k_mat(b_q4k, N, K);
    const auto f_q8_0 = cpu_dequant_q8_0_mat(b_q8_0, N, K);
    std::vector<float> f_f16(K * N), f_bf16(K * N);
    for (int i = 0; i < K * N; ++i) {
        uint16_t u16 = 0;
        std::memcpy(&u16, b_f16.data() + i * 2, 2);
        f_f16[i] = fp16_bits_to_f32(u16);
        std::memcpy(&u16, b_bf16.data() + i * 2, 2);
        f_bf16[i] = bf16_bits_to_f32(u16);
    }

    struct MatCase { const char* name; GpuMatrix m; const std::vector<float>* ref; double max_abs; double rmse; };
    DeviceBuf<uint8_t> db_q4k, db_q8_0, db_q2k, db_q4_1, db_f16, db_bf16;
    auto up = [&](int gt, const std::vector<uint8_t>& b, DeviceBuf<uint8_t>& db) {
        db = DeviceBuf<uint8_t>(b.size());
        db.upload(b);
        return GpuMatrix{db.ptr, gt, K, N, b.size(), 0};
    };
    const MatCase cases[] = {
        {"Q4_K", up(12, b_q4k, db_q4k), &f_q4k, 0.40, 0.06},
        {"Q8_0", up(8, b_q8_0, db_q8_0), &f_q8_0, 0.30, 0.04},
        {"Q2_K", up(10, b_q2k, db_q2k), &f_q2k, 0.45, 0.07},
        {"Q4_1", up(3, b_q4_1, db_q4_1), &f_q4_1, 0.45, 0.07},
        {"F16",  up(1, b_f16, db_f16), &f_f16, 0.05, 0.01},
        {"BF16", up(30, b_bf16, db_bf16), &f_bf16, 0.08, 0.02},
    };

    std::vector<float> h_a(16 * K), h_g(16 * K), h_u(16 * K);
    for (int i = 0; i < 16 * K; ++i) {
        h_a[i] = rng.uniform(-0.8f, 0.8f);
        h_g[i] = rng.uniform(-1.2f, 1.2f);
        h_u[i] = rng.uniform(-0.8f, 0.8f);
    }
    DeviceBuf<float> d_a(16 * K), d_g(16 * K), d_u(16 * K), d_y0(16 * N), d_y1(16 * N);

    for (bool no_tc16 : {false, true}) {
        auto& im = no_tc16 ? impl_off : impl;
        auto& wi = im.ws[0];
        for (int T : {1, 3, 4, 16}) {
            for (const auto& mc : cases) {
                const bool fuse = im.will_consume_q8_1(wi, mc.m, T);
                // Attn gate epilogue parity
                d_a.upload(h_a);
                d_g.upload(h_g);
                d_y0.poison_nan();
                d_y1.poison_nan();
                kern::k_attn_gate<<<(T * K + 255) / 256, 256, 0, wi.stream>>>(d_a.ptr, d_g.ptr, T * K);
                im.project_inner(wi, mc.m, d_a.ptr, d_y0.ptr, T, false);
                if (fuse) {
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(wi.stream));
                    d_a.upload(h_a);
                    d_g.upload(h_g);
                    kern::k_attn_gate_quant_q8_1<<<(T * K + 255) / 256, 256, 0, wi.stream>>>(
                        d_a.ptr, d_g.ptr, reinterpret_cast<kern::Q81BlockRaw*>(wi.q8_1), T * K);
                    wi.q8_1_valid = true; wi.nc_img_valid = false; wi.pf_q8_valid = false; wi.x_f16_fmt = ActBufFormat::Invalid;
                    im.project_inner(wi, mc.m, d_a.ptr, d_y1.ptr, T, true);
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(wi.stream));
                    check_vec_parity(d_y0.download(), d_y1.download(), static_cast<size_t>(T) * N, 1e-4, 1e-5,
                                     (std::string("attn_gate fused vs unfused ") + mc.name + " T=" + std::to_string(T)).c_str());
                } else {
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(wi.stream));
                    std::vector<float> gated(static_cast<size_t>(T) * K);
                    for (int i = 0; i < T * K; ++i) gated[i] = h_a[i] / (1.0f + std::exp(-h_g[i]));
                    check_matmul_parity(*mc.ref, gated, d_y0.download(), T, N, K, mc.max_abs, mc.rmse,
                                        (std::string("attn_gate unfused ref ") + mc.name + " T=" + std::to_string(T)).c_str());
                }

                // SwiGLU epilogue parity (write_f32=false when fused)
                d_g.upload(h_g);
                d_u.upload(h_u);
                d_y0.poison_nan();
                d_y1.poison_nan();
                kern::k_swiglu_inplace<<<(((T * K + 3) >> 2) + 255) / 256, 256, 0, wi.stream>>>(d_g.ptr, d_u.ptr, T * K);
                im.project_inner(wi, mc.m, d_g.ptr, d_y0.ptr, T, false);
                if (fuse) {
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(wi.stream));
                    d_g.upload(h_g);
                    d_u.upload(h_u);
                    kern::k_swiglu_quant_q8_1<<<(T * K + 255) / 256, 256, 0, wi.stream>>>(
                        d_g.ptr, d_u.ptr, reinterpret_cast<kern::Q81BlockRaw*>(wi.q8_1), T * K, false);
                    wi.q8_1_valid = true; wi.nc_img_valid = false; wi.pf_q8_valid = false; wi.x_f16_fmt = ActBufFormat::Invalid;
                    im.project_inner(wi, mc.m, d_g.ptr, d_y1.ptr, T, true);
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(wi.stream));
                    check_vec_parity(d_y0.download(), d_y1.download(), static_cast<size_t>(T) * N, 1e-4, 1e-5,
                                     (std::string("swiglu fused vs unfused ") + mc.name + " T=" + std::to_string(T)).c_str());
                } else {
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(wi.stream));
                    std::vector<float> sw(static_cast<size_t>(T) * K);
                    for (int i = 0; i < T * K; ++i) sw[i] = (h_g[i] / (1.0f + std::exp(-h_g[i]))) * h_u[i];
                    check_matmul_parity(*mc.ref, sw, d_y0.download(), T, N, K, mc.max_abs, mc.rmse,
                                        (std::string("swiglu unfused ref ") + mc.name + " T=" + std::to_string(T)).c_str());
                }
            }
        }
    }
    std::printf("[PASS] test_will_consume_q8_1_and_epilogue_parity\n");
}

static void test_shift_kv_slot_isolation_with_graph(const TempDir& tmp) {
    SynthTargetSpec spec;
    spec.n_layers = 4;
    spec.n_embd = 256;
    spec.n_ff = 512;
    spec.n_head = 2;
    spec.n_kv = 2;
    spec.head_dim = 128;
    spec.vocab = 256;
    spec.sw_win = 16;
    spec.mat_type = 8; // Q8_0
    const auto p = tmp.path / "target_batch_iso.gguf";
    write_synthetic_target_gguf(p, spec);

    for (KvMode kvm : {KvMode::Fp16, KvMode::Q8_0}) {
        GlimmerEngine eng(p.string(), "", 1, 64, kvm, false, 64, "", false, 0, "", 0, 0, 0, 2);
        CHECK_EQ(eng.max_batch(), 2, "GlimmerEngine max_batch must be 2");
        auto& im = *eng.impl_;
        auto& w = im.ws[0];
        const auto& cfg = im.model.cfg;
        const size_t row_bytes = (kvm == KvMode::Q8_0)
            ? static_cast<size_t>(kern::kv8_stride(cfg.n_kv, cfg.head_dim))
            : static_cast<size_t>(cfg.n_kv) * cfg.head_dim * sizeof(__half);

        // Zero both KV slabs so slot 1 starts clean.
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool is_full = (cfg.sw_pattern[l] == 0);
            const size_t cap = static_cast<size_t>(is_full ? im.slot_global_cap : im.slot_swa_cap) * 2;
            void* pk = (kvm == KvMode::Q8_0) ? static_cast<void*>(w.cache_k8[l]) : static_cast<void*>(w.cache_k[l]);
            void* pv = (kvm == KvMode::Q8_0) ? static_cast<void*>(w.cache_v8[l]) : static_cast<void*>(w.cache_v[l]);
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(pk, 0, cap * row_bytes, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(pv, 0, cap * row_bytes, w.stream));
        }

        const int32_t tok_a = 7, tok_b = 19;
        // Run T=1 twice on slot 0 with allow_graph=true to trigger graph_t1 capture + replay.
        im.forward_target(&tok_a, 1, 0, true, false, true);
        im.forward_target(&tok_a, 1, 0, true, false, true);
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        CHECK_TRUE(im.graph_t1 != nullptr, "graph_t1 must be captured before slot-1 isolation check");
        std::vector<float> logits_a(static_cast<size_t>(cfg.vocab_size));
        GLIMMER_CUDA_CHECK(cudaMemcpy(logits_a.data(), w.logits, logits_a.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Snapshot slot 0 KV bytes.
        std::vector<std::vector<uint8_t>> snap_k(cfg.n_layers), snap_v(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool is_full = (cfg.sw_pattern[l] == 0);
            const size_t slab_bytes = static_cast<size_t>(is_full ? im.slot_global_cap : im.slot_swa_cap) * row_bytes;
            snap_k[l].resize(slab_bytes);
            snap_v[l].resize(slab_bytes);
            const void* pk = (kvm == KvMode::Q8_0) ? static_cast<const void*>(w.cache_k8[l]) : static_cast<const void*>(w.cache_k[l]);
            const void* pv = (kvm == KvMode::Q8_0) ? static_cast<const void*>(w.cache_v8[l]) : static_cast<const void*>(w.cache_v[l]);
            GLIMMER_CUDA_CHECK(cudaMemcpy(snap_k[l].data(), pk, slab_bytes, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(snap_v[l].data(), pv, slab_bytes, cudaMemcpyDeviceToHost));
        }

        // Shift KV pointers to slot 1 and run T=1 with allow_graph=false.
        auto shift = [&](int sign) {
            for (int l = 0; l < cfg.n_layers; ++l) {
                const bool is_full = (cfg.sw_pattern[l] == 0);
                const ptrdiff_t delta = static_cast<ptrdiff_t>(
                    static_cast<size_t>(is_full ? im.slot_global_cap : im.slot_swa_cap) *
                    (kvm == KvMode::Q8_0 ? row_bytes : static_cast<size_t>(cfg.n_kv) * cfg.head_dim)) * sign;
                if (kvm == KvMode::Q8_0) { w.cache_k8[l] += delta; w.cache_v8[l] += delta; }
                else { w.cache_k[l] += delta; w.cache_v[l] += delta; }
            }
        };
        shift(+1);
        im.forward_target(&tok_b, 1, 0, true, false, /*allow_graph=*/false);
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        shift(-1);

        // Verify slot 0 is byte-for-byte untouched and slot 1 was populated.
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool is_full = (cfg.sw_pattern[l] == 0);
            const size_t slab_bytes = static_cast<size_t>(is_full ? im.slot_global_cap : im.slot_swa_cap) * row_bytes;
            std::vector<uint8_t> cur0_k(slab_bytes), cur0_v(slab_bytes), cur1_k(slab_bytes), cur1_v(slab_bytes);
            const uint8_t* pk = (kvm == KvMode::Q8_0) ? reinterpret_cast<const uint8_t*>(w.cache_k8[l]) : reinterpret_cast<const uint8_t*>(w.cache_k[l]);
            const uint8_t* pv = (kvm == KvMode::Q8_0) ? reinterpret_cast<const uint8_t*>(w.cache_v8[l]) : reinterpret_cast<const uint8_t*>(w.cache_v[l]);
            GLIMMER_CUDA_CHECK(cudaMemcpy(cur0_k.data(), pk, slab_bytes, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(cur0_v.data(), pv, slab_bytes, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(cur1_k.data(), pk + slab_bytes, slab_bytes, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(cur1_v.data(), pv + slab_bytes, slab_bytes, cudaMemcpyDeviceToHost));
            CHECK_TRUE(cur0_k == snap_k[l] && cur0_v == snap_v[l],
                       "slot 0 KV cache mutated during slot 1 T=1 forward_target");
            bool slot1_nonzero = false;
            for (size_t i = 0; i < row_bytes; ++i) {
                if (cur1_k[i] != 0 || cur1_v[i] != 0) { slot1_nonzero = true; break; }
            }
            CHECK_TRUE(slot1_nonzero, "slot 1 KV cache remained zero after allow_graph=false forward_target");
        }

        // Put the T=1 prompt in slot 1 so removing allow_graph=false in generate_batch fails.
        SampleOptions greedy;
        greedy.temperature = 0.0f;
        std::vector<BatchReq> reqs(2);
        reqs[0].slot = 0;
        reqs[0].prompt_ids = {23, 29, 31, 37, 41};
        reqs[0].max_tokens = 4;
        reqs[0].opts = greedy;
        reqs[1].slot = 1;
        reqs[1].prompt_ids = {11};
        reqs[1].max_tokens = 4;
        reqs[1].opts = greedy;
        const auto bres = eng.generate_batch(reqs);
        CHECK_EQ(bres.size(), 2u, "generate_batch result count mismatch");
        for (size_t i = 0; i < 2; ++i) {
            RunStats st{};
            const auto solo = eng.generate(reqs[i].prompt_ids, reqs[i].max_tokens, greedy, false, st);
            CHECK_TRUE(bres[i].ids == solo, "generate_batch greedy output must match single-slot generate");
        }
    }
    std::printf("[PASS] test_shift_kv_slot_isolation_with_graph\n");
}

static void test_kv_flash_fp32_prefill_parity() {
    constexpr int n_head = 32, n_kv = 2, head_dim = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int stride_q8 = kern::kv8_stride(n_kv, head_dim);
    const int stride_q5 = kern::kvq_stride(n_kv, head_dim, true);
    const int stride_q4 = kern::kvq_stride(n_kv, head_dim, false);
    SplitMix64 rng(0x2468ACE1ULL);

    struct AttnCase { int T; int pos0; int sw_win; int kv_cap; };
    const AttnCase cases[] = {
        {17, 0,   0,  0},    // causal, non-multiple of Q_TILE=4 / K_TILE=32
        {37, 113, 48, 128},  // sliding window + ring wraparound (pos0+T=150 > 128, sw+T=85 <= 128)
    };
    std::vector<float> one_d(head_dim, 1.0f);
    DeviceBuf<float> d_norm(head_dim);
    d_norm.upload(one_d);

    auto check_close = [](const std::vector<float>& ref, const std::vector<float>& got, const char* label) {
        CHECK_TRUE(ref.size() == got.size(), label);
        check_all_finite(ref, label);
        check_all_finite(got, label);
        double max_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            if (d > max_abs) max_abs = d;
        }
        CHECK_TRUE(max_abs < 1e-4, std::string(label) + " max_abs=" + std::to_string(max_abs));
    };

    for (const auto& ac : cases) {
        const int kv_rows = (ac.kv_cap > 0) ? ac.kv_cap : (ac.pos0 + ac.T);
        std::vector<float> h_q(static_cast<size_t>(ac.T) * n_head * head_dim);
        std::vector<float> h_k(static_cast<size_t>(ac.T) * n_kv * head_dim);
        std::vector<float> h_v(static_cast<size_t>(ac.T) * n_kv * head_dim);
        for (float& x : h_q) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : h_k) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : h_v) x = rng.uniform(-0.6f, 0.6f);
        DeviceBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size());
        DeviceBuf<float> d_ref(h_q.size()), d_got(h_q.size());
        DeviceBuf<int> d_pos(1);
        d_pos.upload(&ac.pos0, 1);

        // Q8_0
        {
            DeviceBuf<int8_t> d_k8(static_cast<size_t>(kv_rows) * stride_q8), d_v8(static_cast<size_t>(kv_rows) * stride_q8);
            d_k8.zero(); d_v8.zero();
            if (ac.pos0 > 0) {
                std::vector<float> hk(static_cast<size_t>(ac.pos0) * n_kv * head_dim), hv(hk.size());
                for (float& x : hk) x = rng.uniform(-0.5f, 0.5f);
                for (float& x : hv) x = rng.uniform(-0.5f, 0.5f);
                DeviceBuf<float> d_hk(hk.size()), d_hv(hv.size()); DeviceBuf<int> z(1);
                int z0 = 0; z.upload(&z0, 1); d_hk.upload(hk); d_hv.upload(hv);
                kern::k_qk_norm_rope_kv8<<<dim3(n_kv, ac.pos0), head_dim / 2>>>(
                    nullptr, d_hk.ptr, d_hv.ptr, d_norm.ptr, d_norm.ptr,
                    d_k8.ptr, d_v8.ptr, z.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
            }
            d_q.upload(h_q); d_k.upload(h_k); d_v.upload(h_v);
            d_ref.poison_nan(); d_got.poison_nan();
            kern::k_qk_norm_rope_kv8<<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                d_k8.ptr, d_v8.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
            kern::k_gqa_attention_q8_w<<<dim3(n_head, ac.T), 256>>>(
                d_q.ptr, d_k8.ptr, d_v8.ptr, d_ref.ptr, d_pos.ptr, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, true, scale);
            kern::k_gqa_flash_prefill_q8<<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                d_q.ptr, d_k8.ptr, d_v8.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto base_out = d_got.download();
            check_close(d_ref.download(), base_out, "k_gqa_flash_prefill_q8");

            // Causal isolation: perturb future K/V rows [10..T-1] and confirm query rows [0..9] are unchanged.
            if (ac.T > 10) {
                auto h_k2 = h_k;
                auto h_v2 = h_v;
                for (size_t i = static_cast<size_t>(10) * n_kv * head_dim; i < h_k2.size(); ++i) {
                    h_k2[i] = rng.uniform(-1.5f, 1.5f);
                    h_v2[i] = rng.uniform(-1.5f, 1.5f);
                }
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
        }
        // Q5_0 and Q4_0
        for (int is_q5 = 0; is_q5 <= 1; ++is_q5) {
            const int st = is_q5 ? stride_q5 : stride_q4;
            DeviceBuf<uint8_t> d_kq(static_cast<size_t>(kv_rows) * st), d_vq(static_cast<size_t>(kv_rows) * st);
            d_kq.zero(); d_vq.zero();
            if (ac.pos0 > 0) {
                std::vector<float> hk(static_cast<size_t>(ac.pos0) * n_kv * head_dim), hv(hk.size());
                for (float& x : hk) x = rng.uniform(-0.5f, 0.5f);
                for (float& x : hv) x = rng.uniform(-0.5f, 0.5f);
                DeviceBuf<float> d_hk(hk.size()), d_hv(hv.size()); DeviceBuf<int> z(1);
                int z0 = 0; z.upload(&z0, 1); d_hk.upload(hk); d_hv.upload(hv);
                if (is_q5) kern::k_qk_norm_rope_kvq<true><<<dim3(n_kv, ac.pos0), head_dim / 2>>>(
                    nullptr, d_hk.ptr, d_hv.ptr, d_norm.ptr, d_norm.ptr, d_kq.ptr, d_vq.ptr, z.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                else kern::k_qk_norm_rope_kvq<false><<<dim3(n_kv, ac.pos0), head_dim / 2>>>(
                    nullptr, d_hk.ptr, d_hv.ptr, d_norm.ptr, d_norm.ptr, d_kq.ptr, d_vq.ptr, z.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
            }
            d_q.upload(h_q); d_k.upload(h_k); d_v.upload(h_v);
            d_ref.poison_nan(); d_got.poison_nan();
            if (is_q5) {
                kern::k_qk_norm_rope_kvq<true><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr, d_kq.ptr, d_vq.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                kern::k_gqa_attention_kvq_w<true><<<dim3(n_head, ac.T), 256>>>(
                    d_q.ptr, d_kq.ptr, d_vq.ptr, d_ref.ptr, d_pos.ptr, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, true, scale);
                kern::k_gqa_flash_prefill_kvq<true><<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                    d_q.ptr, d_kq.ptr, d_vq.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            } else {
                kern::k_qk_norm_rope_kvq<false><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr, d_kq.ptr, d_vq.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                kern::k_gqa_attention_kvq_w<false><<<dim3(n_head, ac.T), 256>>>(
                    d_q.ptr, d_kq.ptr, d_vq.ptr, d_ref.ptr, d_pos.ptr, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, true, scale);
                kern::k_gqa_flash_prefill_kvq<false><<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                    d_q.ptr, d_kq.ptr, d_vq.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            }
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto base_out = d_got.download();
            check_close(d_ref.download(), base_out, is_q5 ? "k_gqa_flash_prefill_kvq<Q5>" : "k_gqa_flash_prefill_kvq<Q4>");

            // Causal isolation: perturb future K/V rows [10..T-1] and confirm query rows [0..9] are unchanged.
            if (ac.T > 10) {
                auto h_k2 = h_k;
                auto h_v2 = h_v;
                for (size_t i = static_cast<size_t>(10) * n_kv * head_dim; i < h_k2.size(); ++i) {
                    h_k2[i] = rng.uniform(-1.5f, 1.5f);
                    h_v2[i] = rng.uniform(-1.5f, 1.5f);
                }
                d_q.upload(h_q); d_k.upload(h_k2); d_v.upload(h_v2);
                d_got.poison_nan();
                if (is_q5) {
                    kern::k_qk_norm_rope_kvq<true><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                        d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr, d_kq.ptr, d_vq.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                    kern::k_gqa_flash_prefill_kvq<true><<<dim3((ac.T + 3) / 4, 2 * n_kv), 256>>>(
                        d_q.ptr, d_kq.ptr, d_vq.ptr, d_got.ptr, d_pos.ptr, ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
                } else {
                    kern::k_qk_norm_rope_kvq<false><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                        d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr, d_kq.ptr, d_vq.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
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
    }
    std::printf("[PASS] test_kv_flash_fp32_prefill_parity\n");
}

// Deterministic Q4_K zero-weight cancellation fixture:
// d=1, dmin=1, sc=m=1, every weight nibble=1 -> every dequantized weight is exactly 0.
// Paired with make_cancellation_acts(), any kernel substituting ds.high produces -7.5 per
// 32-elem sub-block (-60 for K=256), and dropping the second-half qsum produces +63.
static std::vector<uint8_t> make_zero_weight_q4k_mat(int N, int K) {
    const int nb = K / 256;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 144, 0);
    const uint16_t h_one = 0x3C00u; // FP16 1.0
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * 144;
            std::memcpy(blk + 0, &h_one, 2); // d = 1.0
            std::memcpy(blk + 2, &h_one, 2); // dmin = 1.0
            // Pack sc[0..7] = 1, m[0..7] = 1 in Q4_K 12-byte scales field:
            blk[4] = 1; blk[5] = 1; blk[6] = 1; blk[7] = 1;
            blk[8] = 1; blk[9] = 1; blk[10] = 1; blk[11] = 1;
            blk[12] = 0x11; blk[13] = 0x11; blk[14] = 0x11; blk[15] = 0x11;
            // Every nibble = 1 -> byte = 0x11.
            std::memset(blk + 16, 0x11, 128);
        }
    }
    return out;
}

// With activations [127, 0.25, ..., 63 (at +16), ..., 0.25], both 16-elem halves have
// nonzero quantized sums (127 and 63 -> 190 total), while ds.high (197.5) != d8 * sum(qs) (190),
// catching both missing second-half qsum and ds.high substitution (-7.5 per sub-block).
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

static void test_dp4a_t16_parity(const cudaDeviceProp& prop) {
    if (prop.major < 6 || (prop.major == 6 && prop.minor < 1)) {
        std::printf("[SKIP] test_dp4a_t16_parity (requires sm_61+)\n");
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
            kern::k_quantize_q8_1<<<(T * K + 255) / 256, 256>>>(
                d_x.ptr, reinterpret_cast<kern::Q81BlockRaw*>(d_q8.ptr), T * K);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            const bool ok = dp4a_sm61::launch_dp4a_t16_q4k(d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, nullptr);
            CHECK_TRUE(ok, "launch_dp4a_t16_q4k returned false");
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            check_matmul_parity(w_ref, h_x, d_y.download(), T, N, K, 0.35, 0.05,
                                ("dp4a_t16 N=" + std::to_string(N) + " T=" + std::to_string(T)).c_str());
        }
    }
    // Zero-weight cancellation regression (K=256, T=4).
    {
        constexpr int Kc = 256, Nc = 64, Tc = 4;
        const auto w_zero = make_zero_weight_q4k_mat(Nc, Kc);
        const auto x_canc = make_cancellation_acts(Tc, Kc);
        DeviceBuf<uint8_t> d_w(w_zero.size() + 16);
        d_w.upload(w_zero.data(), w_zero.size());
        DeviceBuf<float> d_x(x_canc.size()), d_y(static_cast<size_t>(Tc) * Nc);
        DeviceBuf<uint8_t> d_q8(static_cast<size_t>(Tc) * (Kc / 32) * sizeof(kern::Q81BlockRaw));
        d_x.upload(x_canc);
        d_y.poison_nan();
        kern::k_quantize_q8_1<<<(Tc * Kc + 255) / 256, 256>>>(
            d_x.ptr, reinterpret_cast<kern::Q81BlockRaw*>(d_q8.ptr), Tc * Kc);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        CHECK_TRUE(dp4a_sm61::launch_dp4a_t16_q4k(d_w.ptr, d_q8.ptr, d_y.ptr, Kc, Nc, Tc, nullptr),
                   "dp4a_t16 cancellation launch failed");
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto y = d_y.download();
        check_all_finite(y, "dp4a_t16 cancellation");
        for (float v : y) CHECK_TRUE(std::fabs(v) < 1e-4f, "dp4a_t16 zero-weight cancellation failed: got " + std::to_string(v));

        // Misaligned weight pointer must return false without mutating output.
        std::vector<float> sentinel(static_cast<size_t>(Tc) * Nc, 42.0f);
        d_y.upload(sentinel);
        CHECK_TRUE(!dp4a_sm61::launch_dp4a_t16_q4k(d_w.ptr + 1, d_q8.ptr, d_y.ptr, Kc, Nc, Tc, nullptr),
                   "dp4a_t16 must reject misaligned weights");
        const auto y_after = d_y.download();
        for (float v : y_after) CHECK_TRUE(v == 42.0f, "dp4a_t16 mutated output on rejected alignment");
    }
    std::printf("[PASS] test_dp4a_t16_parity\n");
}

static void test_dp4a_pp_parity(const cudaDeviceProp& prop) {
    if (prop.major < 6 || (prop.major == 6 && prop.minor < 1)) {
        std::printf("[SKIP] test_dp4a_pp_parity (requires sm_61+)\n");
        return;
    }
    constexpr int K = 512;
    SplitMix64 rng(0x24681357ULL);
    struct PpShape { int N; int T; };
    const PpShape shapes[] = {
        {64,   17},   // narrow <64,32>, exact
        {65,   17},   // narrow <64,32>, scalar row tail
        {256,  32},   // narrow <64,32>, full tile
        {512,  32},   // narrow <64,32>, N=512 boundary
        {512,  33},   // narrow <64,32>, N<=512 with T>32 (multi token tile)
        {513,  33},   // medium <64,64>, partial row & token tile
        {640,  32},   // narrow <64,32>, T<=32 with N>512
        {640,  33},   // medium <64,64>, T=33
        {640,  64},   // medium <64,64>, grid < 30
        {640,  128},  // medium <64,64>, multi token tile with grid < 30
        {1921, 127},  // large <128,64,true> (16*2=32>=30), scalar stores & partial tiles
        {4096, 64},   // large <128,64,true> (32*1=32>=30), vector float4 stores
    };
    for (const auto& s : shapes) {
        const int N = s.N, T = s.T;
        const auto w_bytes = make_matrix_bytes(12, K, N, rng, 0.15f);
        const auto w_ref = cpu_dequant_q4k_mat(w_bytes, N, K);
        DeviceBuf<uint8_t> d_w(w_bytes.size());
        d_w.upload(w_bytes);
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (float& v : h_x) v = rng.uniform(-0.6f, 0.6f);
        DeviceBuf<float> d_x(h_x.size()), d_y(static_cast<size_t>(T) * N);
        DeviceBuf<uint8_t> d_q8(static_cast<size_t>(T) * (K / 32) * sizeof(kern::Q81BlockRaw));
        d_x.upload(h_x);
        d_y.poison_nan();
        kern::k_quantize_q8_1<<<(T * K + 255) / 256, 256>>>(
            d_x.ptr, reinterpret_cast<kern::Q81BlockRaw*>(d_q8.ptr), T * K);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        const bool ok = dp4a_sm61::launch_dp4a_prefill_q4k(d_w.ptr, d_q8.ptr, d_y.ptr, K, N, T, nullptr);
        CHECK_TRUE(ok, "launch_dp4a_prefill_q4k returned false");
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        check_matmul_parity(w_ref, h_x, d_y.download(), T, N, K, 0.35, 0.05,
                            ("dp4a_pp N=" + std::to_string(N) + " T=" + std::to_string(T)).c_str());
    }
    // Zero-weight cancellation regression (K=256, T=17).
    {
        constexpr int Kc = 256, Nc = 64, Tc = 17;
        const auto w_zero = make_zero_weight_q4k_mat(Nc, Kc);
        const auto x_canc = make_cancellation_acts(Tc, Kc);
        DeviceBuf<uint8_t> d_w(w_zero.size() + 16);
        d_w.upload(w_zero.data(), w_zero.size());
        DeviceBuf<float> d_x(x_canc.size()), d_y(static_cast<size_t>(Tc) * Nc);
        DeviceBuf<uint8_t> d_q8(static_cast<size_t>(Tc) * (Kc / 32) * sizeof(kern::Q81BlockRaw));
        d_x.upload(x_canc);
        d_y.poison_nan();
        kern::k_quantize_q8_1<<<(Tc * Kc + 255) / 256, 256>>>(
            d_x.ptr, reinterpret_cast<kern::Q81BlockRaw*>(d_q8.ptr), Tc * Kc);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        CHECK_TRUE(dp4a_sm61::launch_dp4a_prefill_q4k(d_w.ptr, d_q8.ptr, d_y.ptr, Kc, Nc, Tc, nullptr),
                   "dp4a_pp cancellation launch failed");
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto y = d_y.download();
        check_all_finite(y, "dp4a_pp cancellation");
        for (float v : y) CHECK_TRUE(std::fabs(v) < 1e-4f, "dp4a_pp zero-weight cancellation failed: got " + std::to_string(v));

        // Misaligned weight pointer must return false without mutating output.
        std::vector<float> sentinel(static_cast<size_t>(Tc) * Nc, 42.0f);
        d_y.upload(sentinel);
        CHECK_TRUE(!dp4a_sm61::launch_dp4a_prefill_q4k(d_w.ptr + 1, d_q8.ptr, d_y.ptr, Kc, Nc, Tc, nullptr),
                   "dp4a_pp must reject misaligned weights");
        const auto y_after = d_y.download();
        for (float v : y_after) CHECK_TRUE(v == 42.0f, "dp4a_pp mutated output on rejected alignment");
    }
    std::printf("[PASS] test_dp4a_pp_parity\n");
}

static void test_prefill_q8t_async_kernels_parity(const cudaDeviceProp& prop) {
    if (prop.major < 8) {
        std::printf("[SKIP] test_prefill_q8t_async_kernels_parity (requires sm_80+)\n");
        return;
    }
    constexpr int n_head = 32, n_kv = 2, head_dim = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int stride_q8 = kern::kv8_stride(n_kv, head_dim);
    const int stride_q4 = kern::kvq_stride(n_kv, head_dim, false);
    SplitMix64 rng(0x99887766ULL);

    struct AttnCase { int T; int pos0; int sw_win; int kv_cap; };
    const AttnCase cases[] = {
        {17, 0,   0,  0},    // full causal, non-multiple of Q_TILE=8 / K_TILE=32
        {37, 13,  0,  0},    // full causal with nonzero pos0
        {37, 110, 48, 128},  // sliding window + ring wraparound (pos0+T=147 > 128, sw+T=85 <= 128)
    };

    std::vector<float> one_d(head_dim, 1.0f);
    DeviceBuf<float> d_norm(head_dim);
    d_norm.upload(one_d);

    for (const auto& ac : cases) {
        const int kv_rows = (ac.kv_cap > 0) ? ac.kv_cap : (ac.pos0 + ac.T);
        std::vector<float> h_q(static_cast<size_t>(ac.T) * n_head * head_dim);
        std::vector<float> h_k(static_cast<size_t>(ac.T) * n_kv * head_dim);
        std::vector<float> h_v(static_cast<size_t>(ac.T) * n_kv * head_dim);
        for (float& x : h_q) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : h_k) x = rng.uniform(-0.6f, 0.6f);
        for (float& x : h_v) x = rng.uniform(-0.6f, 0.6f);

        DeviceBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()), d_out(h_q.size());
        DeviceBuf<int> d_pos(1);
        d_pos.upload(&ac.pos0, 1);

        // 1) Q8_0: k_gqa_flash_tc_prefill_q8_q8t_async
        {
            std::vector<int8_t> init_k8(static_cast<size_t>(kv_rows) * stride_q8, 0);
            std::vector<int8_t> init_v8(static_cast<size_t>(kv_rows) * stride_q8, 0);
            // Seed history positions [0..pos0) with deterministic non-zero Q8_0 blocks.
            // For ring-wrapped cases, seed only the newest live historical window so each physical
            // cell is written exactly once (zero race) and build the CPU reference from the immutable snapshot.
            const int hist_start = (ac.kv_cap > 0) ? std::max(0, ac.pos0 - ac.kv_cap) : 0;
            const int hist_len = ac.pos0 - hist_start;
            if (hist_len > 0) {
                std::vector<float> hist_k(static_cast<size_t>(hist_len) * n_kv * head_dim);
                std::vector<float> hist_v(static_cast<size_t>(hist_len) * n_kv * head_dim);
                for (float& x : hist_k) x = rng.uniform(-0.5f, 0.5f);
                for (float& x : hist_v) x = rng.uniform(-0.5f, 0.5f);
                DeviceBuf<float> d_hk(hist_k.size()), d_hv(hist_v.size());
                DeviceBuf<int> d_hpos(1);
                d_hpos.upload(&hist_start, 1);
                d_hk.upload(hist_k);
                d_hv.upload(hist_v);
                DeviceBuf<int8_t> d_k8(init_k8.size()), d_v8(init_v8.size());
                d_k8.zero();
                d_v8.zero();
                kern::k_qk_norm_rope_kv8<<<dim3(n_kv, hist_len), head_dim / 2>>>(
                    nullptr, d_hk.ptr, d_hv.ptr, d_norm.ptr, d_norm.ptr,
                    d_k8.ptr, d_v8.ptr, d_hpos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                init_k8 = d_k8.download();
                init_v8 = d_v8.download();
            }
            DeviceBuf<int8_t> d_k8(init_k8.size()), d_v8(init_v8.size());
            d_k8.upload(init_k8);
            d_v8.upload(init_v8);
            d_q.upload(h_q);
            d_k.upload(h_k);
            d_v.upload(h_v);
            d_out.poison_nan();

            kern::k_qk_norm_rope_kv8<<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                d_k8.ptr, d_v8.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
            kern::k_gqa_flash_tc_prefill_q8_q8t_async<<<dim3((ac.T + 7) / 8, n_kv), 256>>>(
                d_q.ptr, d_k8.ptr, d_v8.ptr, d_out.ptr, d_pos.ptr,
                ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            const auto q_normed = d_q.download();
            const auto k8_host = d_k8.download();
            const auto v8_host = d_v8.download();
            const auto got = d_out.download();
            check_all_finite(got, "k_gqa_flash_tc_prefill_q8_q8t_async");

            auto dec_q8 = [&](const std::vector<int8_t>& buf, int slot, int kv_h, int d) -> float {
                const uint8_t* cell = reinterpret_cast<const uint8_t*>(buf.data()) + static_cast<size_t>(slot) * stride_q8;
                const int idx = kv_h * head_dim + d;
                const int b = idx >> 5;
                uint16_t dh = 0;
                std::memcpy(&dh, cell + n_kv * head_dim + b * 2, 2);
                return fp16_bits_to_f32(dh) * static_cast<float>(static_cast<int8_t>(cell[idx]));
            };
            std::vector<float> ref(got.size(), 0.0f);
            for (int r = 0; r < ac.T; ++r) {
                const int qpos = ac.pos0 + r;
                int start = 0;
                if (ac.sw_win > 0) start = std::max(0, qpos - ac.sw_win + 1);
                if (ac.kv_cap > 0) start = std::max(start, qpos - ac.kv_cap + 1);
                for (int h = 0; h < n_head; ++h) {
                    const int kv_h = h / (n_head / n_kv);
                    const float* qr = q_normed.data() + (static_cast<size_t>(r) * n_head + h) * head_dim;
                    std::vector<float> scores(static_cast<size_t>(qpos - start + 1));
                    float mx = -1e30f;
                    for (int p = start; p <= qpos; ++p) {
                        const int slot = (ac.kv_cap > 0) ? (p % ac.kv_cap) : p;
                        float dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) dot += qr[d] * dec_q8(k8_host, slot, kv_h, d);
                        const float s = dot * scale;
                        scores[p - start] = s;
                        if (s > mx) mx = s;
                    }
                    double sum = 0.0;
                    for (float& s : scores) { s = std::exp(s - mx); sum += s; }
                    const float inv = static_cast<float>(1.0 / sum);
                    float* o = ref.data() + (static_cast<size_t>(r) * n_head + h) * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        float acc = 0.0f;
                        for (int p = start; p <= qpos; ++p) {
                            const int slot = (ac.kv_cap > 0) ? (p % ac.kv_cap) : p;
                            acc += (scores[p - start] * inv) * dec_q8(v8_host, slot, kv_h, d);
                        }
                        o[d] = acc;
                    }
                }
            }
            check_vec_parity(ref, got, ref.size(), 5e-3, 1e-3, "q8_q8t_async vs FP32 ref");
        }

        // 2) Q4_0: k_gqa_flash_tc_prefill_kvq_q8t_async<false>
        {
            std::vector<uint8_t> init_k4(static_cast<size_t>(kv_rows) * stride_q4, 0);
            std::vector<uint8_t> init_v4(static_cast<size_t>(kv_rows) * stride_q4, 0);
            const int hist_start = (ac.kv_cap > 0) ? std::max(0, ac.pos0 - ac.kv_cap) : 0;
            const int hist_len = ac.pos0 - hist_start;
            if (hist_len > 0) {
                std::vector<float> hist_k(static_cast<size_t>(hist_len) * n_kv * head_dim);
                std::vector<float> hist_v(static_cast<size_t>(hist_len) * n_kv * head_dim);
                for (float& x : hist_k) x = rng.uniform(-0.5f, 0.5f);
                for (float& x : hist_v) x = rng.uniform(-0.5f, 0.5f);
                DeviceBuf<float> d_hk(hist_k.size()), d_hv(hist_v.size());
                DeviceBuf<int> d_hpos(1);
                d_hpos.upload(&hist_start, 1);
                d_hk.upload(hist_k);
                d_hv.upload(hist_v);
                DeviceBuf<uint8_t> d_k4(init_k4.size()), d_v4(init_v4.size());
                d_k4.zero();
                d_v4.zero();
                kern::k_qk_norm_rope_kvq<false><<<dim3(n_kv, hist_len), head_dim / 2>>>(
                    nullptr, d_hk.ptr, d_hv.ptr, d_norm.ptr, d_norm.ptr,
                    d_k4.ptr, d_v4.ptr, d_hpos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                init_k4 = d_k4.download();
                init_v4 = d_v4.download();
            }
            DeviceBuf<uint8_t> d_k4(init_k4.size()), d_v4(init_v4.size());
            d_k4.upload(init_k4);
            d_v4.upload(init_v4);
            d_q.upload(h_q);
            d_k.upload(h_k);
            d_v.upload(h_v);
            d_out.poison_nan();

            kern::k_qk_norm_rope_kvq<false><<<dim3(n_head + n_kv, ac.T), head_dim / 2>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_norm.ptr, d_norm.ptr,
                d_k4.ptr, d_v4.ptr, d_pos.ptr, n_head, n_kv, head_dim, 1e-5f, 500000.0f, ac.sw_win > 0, ac.kv_cap);
            kern::k_gqa_flash_tc_prefill_kvq_q8t_async<false><<<dim3((ac.T + 7) / 8, n_kv), 256>>>(
                d_q.ptr, d_k4.ptr, d_v4.ptr, d_out.ptr, d_pos.ptr,
                ac.T, n_head, n_kv, head_dim, ac.sw_win, ac.kv_cap, scale);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            const auto q_normed = d_q.download();
            const auto k4_host = d_k4.download();
            const auto v4_host = d_v4.download();
            const auto got = d_out.download();
            check_all_finite(got, "k_gqa_flash_tc_prefill_kvq_q8t_async<false>");

            auto dec_q4 = [&](const std::vector<uint8_t>& buf, int slot, int kv_h, int d) -> float {
                const uint8_t* cell = buf.data() + static_cast<size_t>(slot) * stride_q4;
                const int b = (kv_h * head_dim + d) >> 5;
                const int j = d & 31;
                const uint8_t* blk = cell + b * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const int qv = (j < 16) ? static_cast<int>(blk[2 + j] & 0x0Fu) : static_cast<int>(blk[2 + j - 16] >> 4);
                return fp16_bits_to_f32(dh) * static_cast<float>(qv - 8);
            };
            std::vector<float> ref(got.size(), 0.0f);
            for (int r = 0; r < ac.T; ++r) {
                const int qpos = ac.pos0 + r;
                int start = 0;
                if (ac.sw_win > 0) start = std::max(0, qpos - ac.sw_win + 1);
                if (ac.kv_cap > 0) start = std::max(start, qpos - ac.kv_cap + 1);
                for (int h = 0; h < n_head; ++h) {
                    const int kv_h = h / (n_head / n_kv);
                    const float* qr = q_normed.data() + (static_cast<size_t>(r) * n_head + h) * head_dim;
                    std::vector<float> scores(static_cast<size_t>(qpos - start + 1));
                    float mx = -1e30f;
                    for (int p = start; p <= qpos; ++p) {
                        const int slot = (ac.kv_cap > 0) ? (p % ac.kv_cap) : p;
                        float dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) dot += qr[d] * dec_q4(k4_host, slot, kv_h, d);
                        const float s = dot * scale;
                        scores[p - start] = s;
                        if (s > mx) mx = s;
                    }
                    double sum = 0.0;
                    for (float& s : scores) { s = std::exp(s - mx); sum += s; }
                    const float inv = static_cast<float>(1.0 / sum);
                    float* o = ref.data() + (static_cast<size_t>(r) * n_head + h) * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        float acc = 0.0f;
                        for (int p = start; p <= qpos; ++p) {
                            const int slot = (ac.kv_cap > 0) ? (p % ac.kv_cap) : p;
                            acc += (scores[p - start] * inv) * dec_q4(v4_host, slot, kv_h, d);
                        }
                        o[d] = acc;
                    }
                }
            }
            check_vec_parity(ref, got, ref.size(), 5e-3, 1e-3, "kvq_q8t_async<Q4_0> vs FP32 ref");
        }
    }
    std::printf("[PASS] test_prefill_q8t_async_kernels_parity\n");
}

static void test_vision_multidim_bounds_check(const TempDir& tmp) {
    auto write_bad_mmproj = [&](const std::filesystem::path& path,
                                const std::vector<uint64_t>& dims, uint32_t tt,
                                size_t payload_bytes) {
        GgufWriter gw;
        gw.add_str("general.architecture", "clip");
        gw.add_u32("clip.vision.image_size", 28);
        gw.add_u32("clip.vision.patch_size", 14);
        gw.add_u32("clip.vision.embedding_length", 32);
        gw.add_u32("clip.vision.feed_forward_length", 64);
        gw.add_u32("clip.vision.block_count", 1);
        gw.add_u32("clip.vision.attention.head_count", 2);
        gw.add_u32("clip.vision.projection_dim", 32);
        std::vector<uint8_t> payload(payload_bytes, 0);
        gw.add_tensor("v.patch_embd.weight", dims, tt, payload);
        gw.write_to(path);
    };

    const struct {
        const char* name;
        std::vector<uint64_t> dims;
        uint32_t tt;
        size_t bytes;
        const char* expect_substr;
    } cases[] = {
        {"mmproj_f16_4d_oob_d2.gguf",   {32, 2, 2, 2},                         1, 128, "exceeds file bounds"},
        {"mmproj_q8_4d_oob_d2.gguf",    {32, 2, 2, 2},                         8,  68, "exceeds file bounds"},
        {"mmproj_f16_4d_ovf_d2.gguf",   {32, 2, 1ULL << 30, 1ULL << 34},       1, 128, "exceeds file bounds"},
        {"mmproj_f16_d0_narrow.gguf",   {(1ULL << 32) + 1ULL, 1},              1,  64, "invalid shape"},
        {"mmproj_q4_0_4d_unsup.gguf",   {32, 4, 2, 2},                         2,  64, "unsupported type"},
    };
    for (const auto& c : cases) {
        const auto path = tmp.path / c.name;
        write_bad_mmproj(path, c.dims, c.tt, c.bytes);
        GlimmerVision vis;
        std::string err;
        const bool ok = vis.load(path.string(), err);
        CHECK_TRUE(!ok, std::string(c.name) + ": expected load failure");
        CHECK_TRUE(err.find(c.expect_substr) != std::string::npos,
                   std::string(c.name) + ": unexpected error: " + err);
    }
    std::printf("[PASS] test_vision_multidim_bounds_check\n");
}

static void test_round3_perf_kernels(const cudaDeviceProp& prop) {
    if (prop.major < 8) {
        std::printf("[SKIP] test_round3_perf_kernels (requires sm_80+)\n");
        return;
    }
    namespace kern = strata::glimmer::kernels;
    namespace tc16 = strata::glimmer::tc16;
    std::mt19937 rng(0x524f554e);
    SplitMix64 rng_mat(0x524f554eULL);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1. TC Split-KV GQA-16 (FP16 + Q8_0) and fused Split-KV S2+gate+Q8_1 parity + boundary tests.
    {
        constexpr int n_head = 32, n_kv = 2, head_dim = 128;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        struct AttnCase { int pos0; int T; int sw_win; int kv_cap; int splits; };
        const AttnCase cases[] = {
            {0,   4,  0,  0,  1},
            {12,  5,  0,  0,  7},
            {95,  8,  0,  0,  16},
            {200, 9,  0,  0,  42},
            {240, 16, 0,  0,  42},
            {10,  16, 0,  0,  42},   // forces empty splits (n_pos_tile < splits)
            {180, 16, 64, 128, 16},  // SWA ring wraparound
            {125, 9,  64, 128, 7},   // SWA wraparound mid-block with partial tile
            {33,  16, 0,  0,  1},    // >32 pos/split: double-buffer tile reuse + odd tail
            {65,  16, 0,  0,  1},    // 3 tiles (65 pos/split) with odd tail
            {97,  16, 0,  0,  1},    // 4 tiles (97 pos/split) with odd tail
            {400, 16, 160, 256, 2},  // multi-tile double-buffer + SWA wraparound
        };
        for (const auto& c : cases) {
            const int total_pos = c.pos0 + c.T;
            const int phys_cap = (c.kv_cap > 0) ? c.kv_cap : total_pos;
            std::vector<float> h_q(static_cast<size_t>(c.T) * n_head * head_dim);
            std::vector<float> h_k(static_cast<size_t>(total_pos) * n_kv * head_dim);
            std::vector<float> h_v(static_cast<size_t>(total_pos) * n_kv * head_dim);
            std::vector<float> h_g(static_cast<size_t>(c.T) * n_head * head_dim);
            for (float& x : h_q) x = dist(rng);
            for (float& x : h_k) x = dist(rng);
            for (float& x : h_v) x = dist(rng);
            for (float& x : h_g) x = dist(rng);

            const size_t q_elems = h_q.size();
            const size_t n_ml = static_cast<size_t>(c.T) * n_head * c.splits;
            DeviceBuf<float> d_q(q_elems), d_g(q_elems), d_po(n_ml * head_dim), d_pm(n_ml), d_pl(n_ml);
            DeviceBuf<float> d_out_ref(q_elems), d_out_tc(q_elems);
            DeviceBuf<int> d_pos(1);
            const int n_q8_blk = static_cast<int>(q_elems / 32);
            DeviceBuf<kern::Q81BlockRaw> d_q8_ref(n_q8_blk), d_q8_fused(n_q8_blk);
            d_q.upload(h_q);
            d_g.upload(h_g);
            d_pos.upload(&c.pos0, 1);

            const dim3 g1_ref(n_kv, (c.T + 1) / 2, c.splits);
            const dim3 g1_tc(n_kv, (c.T + 7) / 8, c.splits);
            const dim3 g2(n_head, c.T);

            // FP16 KV
            {
                const size_t kv_elems = static_cast<size_t>(phys_cap) * n_kv * head_dim;
                std::vector<__half> h_kh(kv_elems, __float2half(0.0f)), h_vh(kv_elems, __float2half(0.0f));
                for (int p = 0; p < total_pos; ++p) {
                    const int slot = (c.kv_cap > 0) ? (p % c.kv_cap) : p;
                    for (int idx = 0; idx < n_kv * head_dim; ++idx) {
                        h_kh[static_cast<size_t>(slot) * n_kv * head_dim + idx] = __float2half(h_k[static_cast<size_t>(p) * n_kv * head_dim + idx]);
                        h_vh[static_cast<size_t>(slot) * n_kv * head_dim + idx] = __float2half(h_v[static_cast<size_t>(p) * n_kv * head_dim + idx]);
                    }
                }
                DeviceBuf<__half> d_ck(kv_elems), d_cv(kv_elems);
                d_ck.upload(h_kh);
                d_cv.upload(h_vh);

                d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan();
                kern::k_gqa_attention_fp16_split_s1<2, false><<<g1_ref, 256>>>(
                    d_q.ptr, d_ck.ptr, d_cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                    d_pos.ptr, c.T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, c.splits);
                kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(
                    d_po.ptr, d_pm.ptr, d_pl.ptr, d_out_ref.ptr, n_head, head_dim, c.splits);

                d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan();
                kern::k_gqa_attention_fp16_tc_split_s1<8, false><<<g1_tc, 256>>>(
                    d_q.ptr, d_ck.ptr, d_cv.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                    d_pos.ptr, c.T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, c.splits);
                kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(
                    d_po.ptr, d_pm.ptr, d_pl.ptr, d_out_tc.ptr, n_head, head_dim, c.splits);
                kern::k_attn_gate_quant_q8_1<<<(static_cast<int>(q_elems) + 255) / 256, 256>>>(
                    d_out_tc.ptr, d_g.ptr, d_q8_ref.ptr, static_cast<int>(q_elems));
                kern::k_gqa_attention_split_s2_gate_q8_1<<<g2, 128>>>(
                    d_po.ptr, d_pm.ptr, d_pl.ptr, d_g.ptr, d_q8_fused.ptr, n_head, c.splits);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

                const auto out_ref = d_out_ref.download();
                const auto out_tc = d_out_tc.download();
                float max_d = 0.0f; double sum_d = 0.0;
                for (size_t i = 0; i < q_elems; ++i) {
                    CHECK_TRUE(std::isfinite(out_tc[i]), "FP16 TC Split-KV non-finite output");
                    const float df = std::fabs(out_tc[i] - out_ref[i]);
                    max_d = std::max(max_d, df);
                    sum_d += df;
                }
                CHECK_TRUE(max_d < 3e-3f && (sum_d / static_cast<double>(q_elems)) < 5e-4,
                           "FP16 TC Split-KV parity mismatch");

                const auto q8_r = d_q8_ref.download();
                const auto q8_f = d_q8_fused.download();
                for (int b = 0; b < n_q8_blk; ++b) {
                    const float dr = __low2float(q8_r[b].ds), df_s = __low2float(q8_f[b].ds);
                    const float sr = __high2float(q8_r[b].ds), sf = __high2float(q8_f[b].ds);
                    CHECK_TRUE(std::isfinite(dr) && std::isfinite(df_s) && std::isfinite(sr) && std::isfinite(sf),
                               "Fused S2+gate+Q8_1 non-finite scale or sum");
                    CHECK_TRUE(std::fabs(sr - sf) <= 1e-4f, "Fused S2+gate+Q8_1 block sum mismatch");
                    for (int j = 0; j < 32; ++j) {
                        const float vr = static_cast<float>(q8_r[b].qs[j]) * dr;
                        const float vf = static_cast<float>(q8_f[b].qs[j]) * df_s;
                        CHECK_TRUE(std::isfinite(vr) && std::isfinite(vf) && std::fabs(vr - vf) <= 1e-5f,
                                   "Fused S2+gate+Q8_1 mismatch vs unfused S2+gate+Q8_1");
                    }
                }
            }

            // Q8_0 KV
            {
                const int stride = kern::kv8_stride(n_kv, head_dim);
                const int nv = n_kv * head_dim;
                std::vector<int8_t> h_k8(static_cast<size_t>(phys_cap) * stride, 0);
                std::vector<int8_t> h_v8(static_cast<size_t>(phys_cap) * stride, 0);
                auto pack_q8 = [&](const std::vector<float>& src, std::vector<int8_t>& dst) {
                    for (int p = 0; p < total_pos; ++p) {
                        const int slot = (c.kv_cap > 0) ? (p % c.kv_cap) : p;
                        int8_t* cell = dst.data() + static_cast<size_t>(slot) * stride;
                        __half* scales = reinterpret_cast<__half*>(cell + nv);
                        for (int grp = 0; grp < nv / 32; ++grp) {
                            float amax = 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                amax = std::max(amax, std::fabs(src[static_cast<size_t>(p) * nv + grp * 32 + j]));
                            }
                            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                            scales[grp] = __float2half(sc);
                            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                const int qv = static_cast<int>(std::lround(src[static_cast<size_t>(p) * nv + grp * 32 + j] * inv));
                                cell[grp * 32 + j] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
                            }
                        }
                    }
                };
                pack_q8(h_k, h_k8);
                pack_q8(h_v, h_v8);
                DeviceBuf<int8_t> d_ck8(h_k8.size()), d_cv8(h_v8.size());
                d_ck8.upload(h_k8);
                d_cv8.upload(h_v8);

                d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan();
                kern::k_gqa_attention_q8_split_s1<2, false><<<g1_ref, 256>>>(
                    d_q.ptr, d_ck8.ptr, d_cv8.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                    d_pos.ptr, c.T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, c.splits);
                kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(
                    d_po.ptr, d_pm.ptr, d_pl.ptr, d_out_ref.ptr, n_head, head_dim, c.splits);

                d_po.poison_nan(); d_pm.poison_nan(); d_pl.poison_nan();
                kern::k_gqa_attention_q8_tc_split_s1<8, false><<<g1_tc, 256>>>(
                    d_q.ptr, d_ck8.ptr, d_cv8.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
                    d_pos.ptr, c.T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, true, scale, c.splits);
                kern::k_gqa_attention_q8_split_s2<<<g2, 128>>>(
                    d_po.ptr, d_pm.ptr, d_pl.ptr, d_out_tc.ptr, n_head, head_dim, c.splits);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

                const auto out_ref = d_out_ref.download();
                const auto out_tc = d_out_tc.download();
                float max_d = 0.0f; double sum_d = 0.0;
                for (size_t i = 0; i < q_elems; ++i) {
                    CHECK_TRUE(std::isfinite(out_tc[i]), "Q8_0 TC Split-KV non-finite output");
                    const float df = std::fabs(out_tc[i] - out_ref[i]);
                    max_d = std::max(max_d, df);
                    sum_d += df;
                }
                CHECK_TRUE(max_d < 3e-3f && (sum_d / static_cast<double>(q_elems)) < 5e-4,
                           "Q8_0 TC Split-KV parity mismatch");
            }
        }
    }

    // 2. Paired Q4_K ffn_gate + ffn_up + SwiGLU + Q8_1 vs unfused Q4_K + k_swiglu_quant_q8_1 (K=1024 -> 4 chunks, triple-buffer reuse).
    {
        const int K = 1024, N = 128;
        const auto bg = make_matrix_bytes(12, K, N, rng_mat, 0.12f);
        const auto bu = make_matrix_bytes(12, K, N, rng_mat, 0.12f);
        DeviceBuf<uint8_t> d_wg(bg.size()), d_wu(bu.size());
        d_wg.upload(bg);
        d_wu.upload(bu);
        for (int T : {4, 8, 9, 16}) {
            std::vector<float> hx(static_cast<size_t>(T) * K);
            for (float& v : hx) v = dist(rng);
            DeviceBuf<float> d_x(hx.size()), d_yg(static_cast<size_t>(T) * N), d_yu(static_cast<size_t>(T) * N);
            DeviceBuf<kern::Q81BlockRaw> d_xq(static_cast<size_t>(T) * (K / 32));
            DeviceBuf<kern::Q81BlockRaw> d_yq_ref(static_cast<size_t>(T) * (N / 32));
            DeviceBuf<kern::Q81BlockRaw> d_yq_fus(static_cast<size_t>(T) * (N / 32));
            d_x.upload(hx);
            kern::k_quantize_q8_1<<<(static_cast<int>(hx.size()) + 255) / 256, 256>>>(d_x.ptr, d_xq.ptr, static_cast<int>(hx.size()));

            CHECK_TRUE(tc16::launch_tc16_q4k(d_wg.ptr, d_xq.ptr, d_yg.ptr, K, N, T, nullptr), "unfused q4k g");
            CHECK_TRUE(tc16::launch_tc16_q4k(d_wu.ptr, d_xq.ptr, d_yu.ptr, K, N, T, nullptr), "unfused q4k u");
            kern::k_swiglu_quant_q8_1<<<(T * N + 255) / 256, 256>>>(d_yg.ptr, d_yu.ptr, d_yq_ref.ptr, T * N, false);

            CHECK_TRUE(tc16::launch_tc16_q4k_ffn_gu_swiglu_q8_1(d_wg.ptr, d_wu.ptr, d_xq.ptr, d_yq_fus.ptr, K, N, T, nullptr),
                       "fused ffn_gu");
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

            const auto ref = d_yq_ref.download();
            const auto fus = d_yq_fus.download();
            for (size_t b = 0; b < ref.size(); ++b) {
                const float dr = __low2float(ref[b].ds), df_s = __low2float(fus[b].ds);
                const float sr = __high2float(ref[b].ds), sf = __high2float(fus[b].ds);
                CHECK_TRUE(std::isfinite(dr) && std::isfinite(df_s) && std::isfinite(sr) && std::isfinite(sf),
                           "Fused Q4_K ffn_gu_swiglu_q8_1 non-finite scale or sum");
                CHECK_TRUE(std::fabs(sr - sf) <= 5e-2f, "Fused Q4_K ffn_gu_swiglu_q8_1 block sum mismatch");
                for (int j = 0; j < 32; ++j) {
                    const float vr = static_cast<float>(ref[b].qs[j]) * dr;
                    const float vf = static_cast<float>(fus[b].qs[j]) * df_s;
                    CHECK_TRUE(std::isfinite(vr) && std::isfinite(vf) && std::fabs(vr - vf) <= 1e-2f,
                               "Fused Q4_K ffn_gu_swiglu_q8_1 mismatch vs unfused");
                }
            }
        }
    }

    // 3. 3-stage single-barrier k_tc16_q4k_multi_cpasync parity (K=1024 -> 4 chunks, triple-buffer reuse).
    {
        const int K = 1024, n0 = 64, n1 = 32, n2 = 32, n3 = 64;
        const auto b0 = make_matrix_bytes(12, K, n0, rng_mat, 0.1f);
        const auto b1 = make_matrix_bytes(12, K, n1, rng_mat, 0.1f);
        const auto b2 = make_matrix_bytes(12, K, n2, rng_mat, 0.1f);
        const auto b3 = make_matrix_bytes(12, K, n3, rng_mat, 0.1f);
        const auto f0 = cpu_dequant_q4k_mat(b0, n0, K);
        const auto f1 = cpu_dequant_q4k_mat(b1, n1, K);
        const auto f2 = cpu_dequant_q4k_mat(b2, n2, K);
        const auto f3 = cpu_dequant_q4k_mat(b3, n3, K);
        DeviceBuf<uint8_t> d0(b0.size()), d1(b1.size()), d2(b2.size()), d3(b3.size());
        d0.upload(b0); d1.upload(b1); d2.upload(b2); d3.upload(b3);
        for (int T : {4, 8, 9, 16}) {
            std::vector<float> hx(static_cast<size_t>(T) * K);
            for (float& v : hx) v = dist(rng);
            DeviceBuf<float> d_x(hx.size()), y0(T * n0), y1(T * n1), y2(T * n2), y3(T * n3);
            DeviceBuf<kern::Q81BlockRaw> d_xq(static_cast<size_t>(T) * (K / 32));
            d_x.upload(hx);
            kern::k_quantize_q8_1<<<(static_cast<int>(hx.size()) + 255) / 256, 256>>>(d_x.ptr, d_xq.ptr, static_cast<int>(hx.size()));
            CHECK_TRUE(tc16::launch_tc16_q4k_multi(
                d0.ptr, y0.ptr, n0, d1.ptr, y1.ptr, n1, d2.ptr, y2.ptr, n2, d3.ptr, y3.ptr, n3,
                d_xq.ptr, K, T, nullptr), "q4k_multi 3-stage");
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            check_matmul_parity(f0, hx, y0.download(), T, n0, K, 0.45, 0.08, "q4k_multi3s y0");
            check_matmul_parity(f1, hx, y1.download(), T, n1, K, 0.45, 0.08, "q4k_multi3s y1");
            check_matmul_parity(f2, hx, y2.download(), T, n2, K, 0.45, 0.08, "q4k_multi3s y2");
            check_matmul_parity(f3, hx, y3.download(), T, n3, K, 0.45, 0.08, "q4k_multi3s y3");
        }
    }

    // 4. Q4_K Split-K wo shape (N=6144, K=4096 -> auto-dispatched BM=32, SK=2) parity.
    {
        const int K = 4096, N = 6144;
        const auto bw = make_matrix_bytes(12, K, N, rng_mat, 0.05f);
        const auto fw = cpu_dequant_q4k_mat(bw, N, K);
        DeviceBuf<uint8_t> d_w(bw.size());
        d_w.upload(bw);
        const int T = 16;
        std::vector<float> hx(static_cast<size_t>(T) * K);
        for (float& v : hx) v = dist(rng);
        DeviceBuf<float> d_x(hx.size()), d_y(static_cast<size_t>(T) * N), d_scr(static_cast<size_t>(2) * T * N);
        DeviceBuf<kern::Q81BlockRaw> d_xq(static_cast<size_t>(T) * (K / 32));
        d_x.upload(hx);
        kern::k_quantize_q8_1<<<(static_cast<int>(hx.size()) + 255) / 256, 256>>>(d_x.ptr, d_xq.ptr, static_cast<int>(hx.size()));
        CHECK_TRUE(tc16::launch_tc16_q4k_splitk(d_w.ptr, d_xq.ptr, d_y.ptr, d_scr.ptr, 2u * T * N, K, N, T, nullptr),
                   "q4k_splitk auto wo-shape BM=32 SK=2");
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        check_matmul_parity(fw, hx, d_y.download(), T, N, K, 0.65, 0.12, "q4k_splitk auto wo-shape");
    }

    std::printf("[PASS] test_round3_perf_kernels\n");
}

// ============================================================================
// Test 7: VRAM diet (pf_scratch skip, host selectors, BF16 taps, aliasing,
//         itemized accounting) and tiled-N FP8/BF16 prefill parity.
// ============================================================================

static void test_vram_diet_and_tiled_prefill(const TempDir& tmp, const cudaDeviceProp& prop) {
    EnvRestore r_i8("GLIMMER_INT8_PREFILL");
    EnvRestore r_sel("GLIMMER_SELECTOR_HOST");
    EnvRestore r_taps("GLIMMER_TAPS_BF16");
    EnvRestore r_lv("GLIMMER_LOW_VRAM");
    EnvRestore r_deq("GLIMMER_NC_DEQ_MIB");

    unset_env_var("GLIMMER_INT8_PREFILL");
    set_env_var("GLIMMER_LOW_VRAM", "0");
    set_env_var("GLIMMER_SELECTOR_HOST", "0");
    set_env_var("GLIMMER_TAPS_BF16", "0");
    unset_env_var("GLIMMER_NC_DEQ_MIB");

    // 7a. Synthetic target+draft GGUF: compare default (device sel, FP32 taps)
    //     vs host-mapped selectors vs BF16 taps.
    const auto tgt_path = tmp.path / "vram_tgt_5l.gguf";
    const auto dft_path = tmp.path / "vram_dft_1l.gguf";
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
    ds.selector_rank = 256;
    write_synthetic_draft_gguf(dft_path, ds);

    std::vector<int32_t> prompt(24);
    for (int i = 0; i < 24; ++i) prompt[i] = (i * 5 + 3) % 50;
    SampleOptions greedy;
    greedy.temperature = 0.0f;

    auto check_itemized_sum = [](const GlimmerEngine& eng, const char* tag) {
        const auto& w = eng.impl_->ws[0];
        const size_t sum = w.bytes_lt_ws + w.bytes_res + w.bytes_x_norm +
                           w.bytes_arena_a + w.bytes_arena_b + w.bytes_shared_act +
                           w.bytes_pf_scratch + w.bytes_nc_deq + w.bytes_target_kv +
                           w.bytes_draft_kv + w.bytes_kv_part_o + w.bytes_logits +
                           w.bytes_taps + w.bytes_draft_scratch + w.bytes_misc;
        CHECK_EQ(sum, w.alloc_bytes, std::string(tag) + ": itemized sum must equal alloc_bytes");
        CHECK_EQ(eng.device_bytes(0), eng.impl_->model.vram_bytes[0] + w.alloc_bytes,
                 std::string(tag) + ": device_bytes must equal model + workspace");
    };

    size_t base_dev_bytes = 0;
    size_t base_taps_bytes = 0;
    size_t sel_bytes = 0;
    std::vector<int32_t> out_base;
    std::vector<int32_t> draft_base;
    {
        GlimmerEngine eng(tgt_path.string(), dft_path.string(), 1, 128, KvMode::Fp16);
        auto& impl = *eng.impl_;
        auto& w = impl.ws[0];
        CHECK_TRUE(w.pf_scratch == nullptr, "pf_scratch must be null when GLIMMER_INT8_PREFILL unset");
        CHECK_EQ(w.bytes_pf_scratch, size_t(0), "bytes_pf_scratch must be 0");
        CHECK_TRUE(w.taps != nullptr && w.taps_bf16 == nullptr, "Expected FP32 taps by default");
        CHECK_TRUE(!impl.model.sel_on_host, "Expected device selectors when GLIMMER_SELECTOR_HOST=0");
        CHECK_TRUE(w.logits_aliased && w.logits == w.res, "Expected logits aliased to res at kMaxChunk=1024");
        check_itemized_sum(eng, "baseline");
        base_dev_bytes = eng.device_bytes(0);
        base_taps_bytes = w.bytes_taps;
        sel_bytes = impl.model.df_sel_pred.bytes + impl.model.df_sel_succ.bytes;
        RunStats st;
        out_base = eng.generate(prompt, 8, greedy, false, st);
        draft_base = impl.draft_propose(out_base.back(), 32);
    }

    // 7b. Host-mapped selectors: exact VRAM delta and bit-identical draft/output IDs.
    {
        set_env_var("GLIMMER_SELECTOR_HOST", "1");
        GlimmerEngine eng(tgt_path.string(), dft_path.string(), 1, 128, KvMode::Fp16);
        auto& impl = *eng.impl_;
        check_itemized_sum(eng, "selector_host");
        if (impl.model.sel_on_host) {
            CHECK_EQ(eng.device_bytes(0) + sel_bytes, base_dev_bytes,
                     "Host-mapped selectors must reduce device_bytes by exact selector table size");
            CHECK_EQ(impl.model.host_mapped_bytes, sel_bytes,
                     "host_mapped_bytes must match selector table size");
        }
        RunStats st;
        const auto out_h = eng.generate(prompt, 8, greedy, false, st);
        const auto draft_h = impl.draft_propose(out_h.back(), 32);
        CHECK_TRUE(out_h == out_base, "Host-mapped selector greedy output mismatch");
        CHECK_TRUE(draft_h == draft_base, "Host-mapped selector draft_propose IDs mismatch");
        set_env_var("GLIMMER_SELECTOR_HOST", "0");
    }

    // 7c. BF16 taps: exact half tap bytes, parity with FP32 taps.
    {
        set_env_var("GLIMMER_TAPS_BF16", "1");
        GlimmerEngine eng(tgt_path.string(), dft_path.string(), 1, 128, KvMode::Fp16);
        auto& impl = *eng.impl_;
        auto& w = impl.ws[0];
        check_itemized_sum(eng, "taps_bf16");
        CHECK_TRUE(w.taps == nullptr && w.taps_bf16 != nullptr, "Expected BF16 taps when GLIMMER_TAPS_BF16=1");
        CHECK_EQ(w.bytes_taps * 2u, base_taps_bytes, "BF16 taps must use half the bytes of FP32 taps");
        CHECK_EQ(eng.device_bytes(0) + (base_taps_bytes / 2u), base_dev_bytes,
                 "BF16 taps must reduce device_bytes by exact half of tap buffer");
        RunStats st;
        const auto out_bf = eng.generate(prompt, 8, greedy, false, st);
        CHECK_TRUE(out_bf == out_base, "BF16 taps greedy output mismatch");
        set_env_var("GLIMMER_TAPS_BF16", "0");
    }

    // 7d. Tiled-N FP8 TC and BF16 TC direct parity + sentinel bounds check.
    {
        const int K = 256, N = 512, T = 32;
        SplitMix64 rng(0x56414d44u);
        auto h_q4k = make_matrix_bytes(12, K, N, rng, 0.2f);
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = static_cast<float>(static_cast<int>((i * 19u + 7u) % 199u) - 99) * 0.01f;
        }
        std::vector<__nv_bfloat16> h_x_bf16(h_x.size());
        for (size_t i = 0; i < h_x.size(); ++i) h_x_bf16[i] = __float2bfloat16_rn(h_x[i]);

        DeviceBuf<uint8_t> d_w(h_q4k.size());
        d_w.upload(h_q4k);
        DeviceBuf<float> d_x(h_x.size());
        d_x.upload(h_x);
        DeviceBuf<__nv_bfloat16> d_x_bf16(h_x_bf16.size());
        d_x_bf16.upload(h_x_bf16);
        DeviceBuf<float> d_y_ref(static_cast<size_t>(T) * N);
        DeviceBuf<float> d_y_tile(static_cast<size_t>(T) * N);
        DeviceBuf<__nv_bfloat16> d_deq(static_cast<size_t>(N) * K);
        const int tile_n = 128;
        DeviceBuf<__nv_bfloat16> d_deq_tile(static_cast<size_t>(tile_n) * K);
        const size_t w_row_bytes = row_byte_size(12, K);

        cublasHandle_t cublas = nullptr;
        cublasLtHandle_t lt = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) throw TestFailure("cublasCreate failed");
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(cublas);
            throw TestFailure("cublasLtCreate failed");
        }
        DeviceBuf<uint8_t> d_lt_ws(8 * 1024 * 1024);

        try {
            // BF16 TC tiled-N vs full-N (4 tiles of 128 rows with ldc=N=512).
            if (prop.major >= 8) {
                strata::nemochonk::NcLinearWeight nw_full{strata::nemochonk::NcQuantType::Q4_K, nullptr, {d_w.ptr}, nullptr, N, K, false, false};
                strata::nemochonk::nc_kquant_linear_f32(
                    cublas, d_x_bf16.ptr, nullptr, nw_full, d_y_ref.ptr, T,
                    d_deq.ptr, nullptr, nullptr, static_cast<size_t>(N) * K, N);

                constexpr float kSentinel = -12345.0f;
                std::vector<float> h_sent(static_cast<size_t>(T) * N, kSentinel);
                d_y_tile.upload(h_sent);
                // Write only tile 0 first and verify columns [128..511] keep exact sentinel.
                strata::nemochonk::NcLinearWeight nw_t0{strata::nemochonk::NcQuantType::Q4_K, nullptr, {d_w.ptr}, nullptr, tile_n, K, false, false};
                strata::nemochonk::nc_kquant_linear_f32(
                    cublas, d_x_bf16.ptr, nullptr, nw_t0, d_y_tile.ptr, T,
                    d_deq_tile.ptr, nullptr, nullptr, static_cast<size_t>(tile_n) * K, N);
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto h_after_t0 = d_y_tile.download();
                for (int t = 0; t < T; ++t) {
                    for (int n = tile_n; n < N; ++n) {
                        CHECK_EQ(h_after_t0[static_cast<size_t>(t) * N + n], kSentinel,
                                 "BF16 tiled-N wrote outside tile 0");
                    }
                }
                for (int n0 = tile_n; n0 < N; n0 += tile_n) {
                    strata::nemochonk::NcLinearWeight nw_ti{
                        strata::nemochonk::NcQuantType::Q4_K, nullptr,
                        {d_w.ptr + static_cast<size_t>(n0) * w_row_bytes}, nullptr,
                        tile_n, K, false, false};
                    strata::nemochonk::nc_kquant_linear_f32(
                        cublas, d_x_bf16.ptr, nullptr, nw_ti, d_y_tile.ptr + n0, T,
                        d_deq_tile.ptr, nullptr, nullptr, static_cast<size_t>(tile_n) * K, N);
                }
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto h_ref = d_y_ref.download();
                auto h_tiled = d_y_tile.download();
                check_all_finite(h_ref, "BF16 full-N ref");
                check_all_finite(h_tiled, "BF16 tiled-N got");
                float max_diff = 0.0f;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    max_diff = std::max(max_diff, std::fabs(h_ref[i] - h_tiled[i]));
                }
                CHECK_TRUE(std::isfinite(max_diff) && max_diff < 1e-2f,
                           "BF16 tiled-N mismatch vs full-N: max_diff=" + std::to_string(max_diff));
            }

            // FP8 TC tiled-N vs full-N (sm_89+; 4 tiles of 128 rows with ldy=N=512).
            if (prop.major > 8 || (prop.major == 8 && prop.minor >= 9)) {
                DeviceBuf<__nv_fp8_e4m3> d_a_fp8(static_cast<size_t>(T) * K);
                DeviceBuf<__nv_fp8_e4m3> d_w_fp8(static_cast<size_t>(N) * K);
                DeviceBuf<__nv_fp8_e4m3> d_w_fp8_tile(static_cast<size_t>(tile_n) * K);
                tc16::k_f32_to_fp8<<<(T * K + 255) / 256, 256>>>(d_x.ptr, d_a_fp8.ptr, static_cast<int64_t>(T) * K);
                strata::nemochonk::nc_dequant_to_fp8(
                    strata::nemochonk::NcQuantType::Q4_K, d_w.ptr, d_w_fp8.ptr, static_cast<int64_t>(N) * K, nullptr);
                CHECK_TRUE(tc16::fp8_lt_gemm(lt, d_lt_ws.ptr, 8 * 1024 * 1024,
                                             d_w_fp8.ptr, d_a_fp8.ptr, d_y_ref.ptr, T, N, K, nullptr, N),
                           "FP8 full-N fp8_lt_gemm failed");

                constexpr float kSentinel = -12345.0f;
                std::vector<float> h_sent(static_cast<size_t>(T) * N, kSentinel);
                d_y_tile.upload(h_sent);
                strata::nemochonk::nc_dequant_to_fp8(
                    strata::nemochonk::NcQuantType::Q4_K, d_w.ptr, d_w_fp8_tile.ptr,
                    static_cast<int64_t>(tile_n) * K, nullptr);
                CHECK_TRUE(tc16::fp8_lt_gemm(lt, d_lt_ws.ptr, 8 * 1024 * 1024,
                                             d_w_fp8_tile.ptr, d_a_fp8.ptr, d_y_tile.ptr, T, tile_n, K, nullptr, N),
                           "FP8 tile 0 fp8_lt_gemm failed");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto h_after_t0 = d_y_tile.download();
                for (int t = 0; t < T; ++t) {
                    for (int n = tile_n; n < N; ++n) {
                        CHECK_EQ(h_after_t0[static_cast<size_t>(t) * N + n], kSentinel,
                                 "FP8 tiled-N wrote outside tile 0");
                    }
                }
                for (int n0 = tile_n; n0 < N; n0 += tile_n) {
                    strata::nemochonk::nc_dequant_to_fp8(
                        strata::nemochonk::NcQuantType::Q4_K,
                        d_w.ptr + static_cast<size_t>(n0) * w_row_bytes,
                        d_w_fp8_tile.ptr, static_cast<int64_t>(tile_n) * K, nullptr);
                    CHECK_TRUE(tc16::fp8_lt_gemm(lt, d_lt_ws.ptr, 8 * 1024 * 1024,
                                                 d_w_fp8_tile.ptr, d_a_fp8.ptr, d_y_tile.ptr + n0, T, tile_n, K, nullptr, N),
                               "FP8 tiled-N fp8_lt_gemm failed");
                }
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto h_ref = d_y_ref.download();
                auto h_tiled = d_y_tile.download();
                check_all_finite(h_ref, "FP8 full-N ref");
                check_all_finite(h_tiled, "FP8 tiled-N got");
                float max_diff = 0.0f;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    max_diff = std::max(max_diff, std::fabs(h_ref[i] - h_tiled[i]));
                }
                CHECK_TRUE(std::isfinite(max_diff) && max_diff < 1e-2f,
                           "FP8 tiled-N mismatch vs full-N: max_diff=" + std::to_string(max_diff));
            }
        } catch (...) {
            cublasLtDestroy(lt);
            cublasDestroy(cublas);
            throw;
        }
        cublasLtDestroy(lt);
        cublasDestroy(cublas);
    }

    std::printf("[PASS] test_vram_diet_and_tiled_prefill\n");
}

void test_batch_split_kv_attention_parity() {
    SplitMix64 rng(20261221ULL);
    constexpr int B = 4;
    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int head_dim = 128;
    constexpr int max_splits = 64;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> h_q(static_cast<size_t>(B) * n_head * head_dim);
    for (float& v : h_q) v = rng.uniform(-0.5f, 0.5f);
    DeviceBuf<float> d_q(h_q.size());
    d_q.upload(h_q);

    const size_t n_ml = static_cast<size_t>(B) * n_head * max_splits;
    DeviceBuf<float> d_part_o(n_ml * head_dim), d_part_m(n_ml), d_part_l(n_ml);
    DeviceBuf<float> d_ref(static_cast<size_t>(B) * n_head * head_dim);
    DeviceBuf<float> d_out(static_cast<size_t>(B) * n_head * head_dim);
    DeviceBuf<int> d_pos(B);
    DeviceBuf<size_t> d_base(B);

    struct Case {
        const char* name;
        int slot_cap;
        int sw_win;
        int kv_cap;
        std::vector<int> pos;
    };
    const std::vector<Case> cases = {
        {"global_mixed_pos", 640, 0, 0, {1, 130, 513, 600}},
        {"swa_ring_wrap", 128, 64, 128, {10, 127, 150, 220}},
    };
    const int split_counts[] = {1, 2, 7, 16, 32};

    for (const auto& tc : cases) {
        const size_t total_rows = static_cast<size_t>(B) * tc.slot_cap;
        std::vector<size_t> h_base(B);
        for (int r = 0; r < B; ++r) h_base[r] = static_cast<size_t>(r) * tc.slot_cap;
        d_pos.upload(tc.pos);
        d_base.upload(h_base);

        // FP16 KV parity
        {
            const size_t kv_elems = total_rows * n_kv * head_dim;
            std::vector<__half> hk(kv_elems), hv(kv_elems);
            for (size_t i = 0; i < kv_elems; ++i) {
                hk[i] = __float2half_rn(rng.uniform(-0.5f, 0.5f));
                hv[i] = __float2half_rn(rng.uniform(-0.5f, 0.5f));
            }
            DeviceBuf<__half> d_k(kv_elems), d_v(kv_elems);
            d_k.upload(hk);
            d_v.upload(hv);
            kernels::k_gqa_attention_fp16_batch_w<<<dim3(n_head, B), 256>>>(
                d_q.ptr, d_k.ptr, d_v.ptr, d_ref.ptr,
                d_pos.ptr, d_base.ptr, n_head, n_kv, head_dim, tc.sw_win, tc.kv_cap, scale);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto h_ref = d_ref.download();

            for (int sp : split_counts) {
                d_out.poison_nan();
                kernels::k_gqa_attention_fp16_batch_split_s1<false><<<dim3(n_kv, B, sp), 256>>>(
                    d_q.ptr, d_k.ptr, d_v.ptr,
                    d_part_o.ptr, d_part_m.ptr, d_part_l.ptr,
                    d_pos.ptr, d_base.ptr, n_head, n_kv, head_dim, tc.sw_win, tc.kv_cap, scale, sp);
                kernels::k_gqa_attention_q8_split_s2<<<dim3(n_head, B), 128>>>(
                    d_part_o.ptr, d_part_m.ptr, d_part_l.ptr, d_out.ptr, n_head, head_dim, sp);
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto h_out = d_out.download();
                check_all_finite(h_ref, "FP16 batch split ref");
                check_all_finite(h_out, "FP16 batch split got");
                double max_abs = 0.0;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_out[i]));
                }
                if (!std::isfinite(max_abs) || max_abs > 1e-4) {
                    throw std::runtime_error(std::string("FP16 batch split parity failed: ") +
                                             tc.name + " splits=" + std::to_string(sp) +
                                             " max_abs=" + std::to_string(max_abs));
                }
            }
        }

        // Q8_0 KV parity
        {
            const int nv = n_kv * head_dim;
            const int stride = kernels::kv8_stride(n_kv, head_dim);
            const size_t kv_bytes = total_rows * stride;
            std::vector<int8_t> hk8(kv_bytes), hv8(kv_bytes);
            for (size_t r = 0; r < total_rows; ++r) {
                int8_t* kr = hk8.data() + r * stride;
                int8_t* vr = hv8.data() + r * stride;
                for (int i = 0; i < nv; ++i) {
                    kr[i] = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 241ULL) - 120);
                    vr[i] = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 241ULL) - 120);
                }
                auto* ks = reinterpret_cast<__half*>(kr + nv);
                auto* vs = reinterpret_cast<__half*>(vr + nv);
                for (int g = 0; g < nv / 32; ++g) {
                    ks[g] = __float2half_rn(rng.uniform(0.002f, 0.01f));
                    vs[g] = __float2half_rn(rng.uniform(0.002f, 0.01f));
                }
            }
            DeviceBuf<int8_t> d_k8(kv_bytes), d_v8(kv_bytes);
            d_k8.upload(hk8);
            d_v8.upload(hv8);
            kernels::k_gqa_attention_q8_batch_w<<<dim3(n_head, B), 256>>>(
                d_q.ptr, d_k8.ptr, d_v8.ptr, d_ref.ptr,
                d_pos.ptr, d_base.ptr, n_head, n_kv, head_dim, tc.sw_win, tc.kv_cap, scale);
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto h_ref = d_ref.download();

            for (int sp : split_counts) {
                d_out.poison_nan();
                kernels::k_gqa_attention_q8_batch_split_s1<false><<<dim3(n_kv, B, sp), 256>>>(
                    d_q.ptr, d_k8.ptr, d_v8.ptr,
                    d_part_o.ptr, d_part_m.ptr, d_part_l.ptr,
                    d_pos.ptr, d_base.ptr, n_head, n_kv, head_dim, tc.sw_win, tc.kv_cap, scale, sp);
                kernels::k_gqa_attention_q8_split_s2<<<dim3(n_head, B), 128>>>(
                    d_part_o.ptr, d_part_m.ptr, d_part_l.ptr, d_out.ptr, n_head, head_dim, sp);
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto h_out = d_out.download();
                check_all_finite(h_ref, "Q8_0 batch split ref");
                check_all_finite(h_out, "Q8_0 batch split got");
                double max_abs = 0.0;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_ref[i]) - h_out[i]));
                }
                if (!std::isfinite(max_abs) || max_abs > 1e-4) {
                    throw std::runtime_error(std::string("Q8_0 batch split parity failed: ") +
                                             tc.name + " splits=" + std::to_string(sp) +
                                             " max_abs=" + std::to_string(max_abs));
                }
            }
        }
    }

    std::printf("[PASS] test_batch_split_kv_attention_parity\n");
}

void test_batch_multislot_sampling_and_isolation(const TempDir& tmp) {
    SynthTargetSpec spec;
    spec.n_layers = 4;
    spec.n_embd = 256;
    spec.n_ff = 512;
    spec.n_head = 4;
    spec.n_kv = 2;
    spec.head_dim = 128;
    spec.vocab = 256;
    spec.sw_win = 16;
    spec.mat_type = 12; // Q4_K (exercises fused launch_tc16_q4k_multi at B=4)
    const auto p = tmp.path / "target_batch_q4k.gguf";
    write_synthetic_target_gguf(p, spec);

    const std::vector<std::vector<int32_t>> prompts = {
        {1, 2, 3, 4, 5, 6},
        {9, 8, 7, 6, 5, 4, 3, 2, 1},
        {4, 4, 4, 4, 4, 4, 4},
        {10, 20, 30, 40, 50},
    };
    std::vector<SampleOptions> opts(4);
    opts[0].temperature = 0.0f;
    opts[0].seed = 11;
    opts[1].temperature = 0.8f;
    opts[1].top_k = 16;
    opts[1].top_p = 0.9f;
    opts[1].min_p = 0.05f;
    opts[1].seed = 123;
    opts[2].temperature = 0.0f;
    opts[2].penalty_repeat = 1.5f;
    opts[2].penalty_freq = 0.3f;
    opts[2].penalty_present = 0.2f;
    opts[2].penalty_last_n = 16;
    opts[2].seed = 77;
    opts[3].temperature = 0.7f;
    opts[3].top_k = 32;
    opts[3].penalty_repeat = 1.3f;
    opts[3].penalty_last_n = 8;
    opts[3].seed = 999;

    const int max_new = 8;
    for (KvMode kv : {KvMode::Fp16, KvMode::Q8_0}) {
        std::vector<std::vector<int32_t>> ref(4);
        {
            GlimmerEngine single(p.string(), "", 1, 512, kv);
            for (int i = 0; i < 4; ++i) {
                RunStats st{};
                ref[i] = single.generate(prompts[i], max_new, opts[i], false, st);
            }
        }

        GlimmerEngine batch(p.string(), "", 1, 512, kv,
                            false, 512, "", true, 0, "", 0, 0, 0, /*max_batch=*/4);
        CHECK_EQ(batch.max_batch(), 4, "batch.max_batch() mismatch");
        CHECK_EQ(batch.slot_capacity(), 128, "batch.slot_capacity() mismatch");

        // 1) Mixed greedy + sampled + penalized parity + KV isolation across 4 concurrent slots
        std::vector<BatchReq> reqs(4);
        for (int i = 0; i < 4; ++i) {
            reqs[i].slot = i;
            reqs[i].prompt_ids = prompts[i];
            reqs[i].max_tokens = max_new;
            reqs[i].opts = opts[i];
            reqs[i].reuse_prefix = false;
        }
        const auto res = batch.generate_batch(reqs);
        CHECK_EQ(res.size(), size_t(4), "batch result count mismatch");
        for (int i = 0; i < 4; ++i) {
            CHECK_TRUE(res[i].ids == ref[i],
                       std::string("batch slot ") + std::to_string(i) + " diverged from single-slot ref (kv=" +
                           (kv == KvMode::Q8_0 ? "q8_0" : "fp16") + ")");
        }

        // 2) Multi-turn prefix reuse on slot 0 + cancel/recovery on slot 2
        std::mt19937_64 r0(11), r2(77);
        std::vector<int32_t> ph0, ph2;
        int32_t t0 = 0, t2 = 0;
        int cached0 = 0, fresh0 = 0, cached2 = 0, fresh2 = 0;
        double pp0 = 0.0, pp2 = 0.0;
        std::vector<int32_t> p0_ext = prompts[0];
        p0_ext.push_back(7);
        p0_ext.push_back(8);
        CHECK_TRUE(batch.prefill_slot(0, p0_ext, 4, opts[0], true, r0, ph0, t0, cached0, fresh0, pp0),
                   "slot 0 prefix-reuse prefill should succeed");
        CHECK_TRUE(cached0 > 0, "slot 0 prefix reuse expected cached > 0");
        CHECK_TRUE(cached0 + fresh0 == static_cast<int>(p0_ext.size()), "slot 0 cached+fresh mismatch");

        // Cancel slot 2 on first chunk callback (force multi-chunk check only if kMaxChunk < len; here verify direct false)
        const bool ok_cancel = batch.prefill_slot(2, prompts[2], 4, opts[0], false, r2, ph2, t2, cached2, fresh2, pp2,
                                                  [](int /*done*/, int /*total*/, double) { return false; });
        CHECK_TRUE(!ok_cancel, "prefill_slot should return false when on_chunk cancels");
        CHECK_TRUE(batch.prefill_slot(2, prompts[2], max_new, opts[2], true, r2, ph2, t2, cached2, fresh2, pp2),
                   "slot 2 recovery prefill should succeed");
        CHECK_EQ(cached2, 0, "corrupted slot 2 must not reuse prefix on recovery");
        CHECK_EQ(t2, ref[2][0], "recovered slot 2 token 0 mismatch");
    }

    std::printf("[PASS] test_batch_multislot_sampling_and_isolation\n");
}

static void test_bugsquash_regressions(const TempDir& tmp, const cudaDeviceProp& prop) {
    // (a1) k_compact_tree_taps_bf16 non-identity path compaction {0, 2, 5, 11}
    {
        constexpr int H = 64, P = 16;
        const int row_elems = 5 * H;
        std::vector<__nv_bfloat16> h_taps(static_cast<size_t>(P) * row_elems);
        for (int r = 0; r < P; ++r) {
            for (int c = 0; c < row_elems; ++c) {
                h_taps[static_cast<size_t>(r) * row_elems + c] =
                    __float2bfloat16(static_cast<float>(r * 1000 + c) * 0.01f);
            }
        }
        const int32_t path[4] = {0, 2, 5, 11};
        DeviceBuf<__nv_bfloat16> d_taps(h_taps.size());
        DeviceBuf<int32_t> d_path(4);
        d_taps.upload(h_taps);
        d_path.upload(path, 4);
        const unsigned n_vec = static_cast<unsigned>(row_elems >> 3);
        kern::k_compact_tree_taps_bf16<<<(n_vec + 255u) / 256u, 256>>>(d_taps.ptr, d_path.ptr, H, 4);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_taps.download();
        for (int i = 0; i < 4; ++i) {
            for (int c = 0; c < row_elems; ++c) {
                const uint16_t exp_b = *reinterpret_cast<const uint16_t*>(&h_taps[static_cast<size_t>(path[i]) * row_elems + c]);
                const uint16_t got_b = *reinterpret_cast<const uint16_t*>(&got[static_cast<size_t>(i) * row_elems + c]);
                CHECK_EQ(got_b, exp_b, "k_compact_tree_taps_bf16 mismatch");
            }
        }
    }

    // (a2) k_compact_tree_kv_fp16 non-power-of-two ring wrap (kv_cap=1536, base_pos=1535, path={0,2})
    {
        constexpr int kv_cap = 1536, n_kv = 2, head_dim = 128;
        const size_t elems = static_cast<size_t>(kv_cap) * n_kv * head_dim;
        std::vector<__half> hk(elems, __float2half(0.0f)), hv(elems, __float2half(0.0f));
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            for (int d = 0; d < head_dim; ++d) {
                hk[(static_cast<size_t>(1) * n_kv + kvh) * head_dim + d] = __float2half(static_cast<float>(100 + kvh * 10 + d));
                hv[(static_cast<size_t>(1) * n_kv + kvh) * head_dim + d] = __float2half(static_cast<float>(200 + kvh * 10 + d));
            }
        }
        const int32_t path[2] = {0, 2};
        DeviceBuf<__half> d_k(elems), d_v(elems);
        DeviceBuf<int32_t> d_path(2);
        d_k.upload(hk);
        d_v.upload(hv);
        d_path.upload(path, 2);
        kern::k_compact_tree_kv_fp16<<<n_kv, head_dim>>>(d_k.ptr, d_v.ptr, d_path.ptr, 1535, 2, n_kv, head_dim, kv_cap);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto gk = d_k.download();
        const auto gv = d_v.download();
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            for (int d = 0; d < head_dim; ++d) {
                CHECK_EQ(__half2float(gk[(static_cast<size_t>(0) * n_kv + kvh) * head_dim + d]),
                         __half2float(hk[(static_cast<size_t>(1) * n_kv + kvh) * head_dim + d]),
                         "k_compact_tree_kv_fp16 non-pow2 K wrap mismatch");
                CHECK_EQ(__half2float(gv[(static_cast<size_t>(0) * n_kv + kvh) * head_dim + d]),
                         __half2float(hv[(static_cast<size_t>(1) * n_kv + kvh) * head_dim + d]),
                         "k_compact_tree_kv_fp16 non-pow2 V wrap mismatch");
            }
        }
    }

    // (b) tree_pos_off sibling top_k=0 and top_k=64 parity (8008bf742)
    {
        constexpr int vocab = 128;
        std::vector<float> row_logits(vocab);
        for (int i = 0; i < vocab; ++i) row_logits[i] = -0.05f * static_cast<float>((i * 13) % 37);
        std::vector<float> batch_logits(static_cast<size_t>(3) * vocab);
        for (int r = 0; r < 3; ++r) {
            std::memcpy(batch_logits.data() + static_cast<size_t>(r) * vocab, row_logits.data(), vocab * sizeof(float));
        }
        const int32_t tree_pos[3] = {0, 1, 1};
        DeviceBuf<float> d_bl(batch_logits.size()), d_sl(vocab);
        DeviceBuf<int32_t> d_tpos(3), d_out3(3), d_out1(1);
        d_bl.upload(batch_logits);
        d_sl.upload(row_logits);
        d_tpos.upload(tree_pos, 3);
        for (int top_k : {0, 64}) {
            kern::k_verify_exp_race<<<3, 256>>>(
                d_bl.ptr, nullptr, d_out3.ptr, nullptr, vocab, 1.0f, top_k, 1.0f, 0.0f, 12345ULL, 100ULL, d_tpos.ptr);
            kern::k_verify_exp_race<<<1, 256>>>(
                d_sl.ptr, nullptr, d_out1.ptr, nullptr, vocab, 1.0f, top_k, 1.0f, 0.0f, 12345ULL, 101ULL, nullptr);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            const auto o3 = d_out3.download();
            const int32_t ref_tok = d_out1.download()[0];
            CHECK_EQ(o3[1], ref_tok, "tree_pos_off sibling 1 mismatch for top_k=" + std::to_string(top_k));
            CHECK_EQ(o3[2], ref_tok, "tree_pos_off sibling 2 mismatch for top_k=" + std::to_string(top_k));
        }
    }

    // (c) k_sample_logits zero RNG draw + barrier + deterministic multi-chunk check
    {
        auto splitmix_u = [](uint64_t seed, int row) -> float {
            uint64_t z = seed + static_cast<uint64_t>(row) * 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        };
        const int32_t poison_id = -999;

        std::vector<float> logits = {-100.0f, 0.0f};
        DeviceBuf<float> d_l(2);
        DeviceBuf<int32_t> d_out(1);
        d_l.upload(logits);
        d_out.upload(&poison_id, 1);
        kern::k_sample_logits<<<1, 256>>>(d_l.ptr, d_out.ptr, 2, 1.0f, 0.5f, 0ULL);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        CHECK_EQ(d_out.download()[0], 1, "k_sample_logits zero RNG draw must not select min_p-excluded token 0");

        std::vector<float> zeros(256, 0.0f);
        DeviceBuf<float> d_z(256);
        d_z.upload(zeros);
        d_out.upload(&poison_id, 1);
        kern::k_sample_logits<<<1, 256>>>(d_z.ptr, d_out.ptr, 256, 1.0f, 0.0f, 7ULL);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const int32_t zid = d_out.download()[0];
        const int32_t exp_zid = static_cast<int32_t>(splitmix_u(7ULL, 0) * 256.0f);
        CHECK_EQ(zid, exp_zid, "k_sample_logits all-zero logits deterministic id mismatch");

        // Nonuniform multi-chunk (vocab=600 > 256) with min_p filtering
        constexpr int v600 = 600;
        std::vector<float> nonunif(v600, -10.0f);
        nonunif[17] = 1.0f;
        nonunif[255] = 2.0f;
        nonunif[311] = 3.0f;
        nonunif[599] = 2.5f;
        const float min_p = 0.1f;
        const float row_max = 3.0f;
        const float min_logit = row_max + std::log(min_p);
        float cpu_sum = 0.0f;
        for (int i = 0; i < v600; ++i) {
            if (nonunif[i] >= min_logit) cpu_sum += std::exp(nonunif[i] - row_max);
        }
        const float target = splitmix_u(1234ULL, 0) * cpu_sum;
        float acc = 0.0f;
        int32_t exp_mc = 599;
        for (int i = 0; i < v600; ++i) {
            if (nonunif[i] >= min_logit) {
                acc += std::exp(nonunif[i] - row_max);
                if (acc > target) { exp_mc = i; break; }
            }
        }
        DeviceBuf<float> d_mc(v600);
        d_mc.upload(nonunif);
        d_out.upload(&poison_id, 1);
        kern::k_sample_logits<<<1, 256>>>(d_mc.ptr, d_out.ptr, v600, 1.0f, min_p, 1234ULL);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        CHECK_EQ(d_out.download()[0], exp_mc, "k_sample_logits multi-chunk nonuniform mismatch");
    }

    // (d) GLIMMER_LOW_VRAM=1 forces chunk=256 and taps_bf16=true; verify real do_tree dispatch + BF16 compaction
    const auto tree_tgt = tmp.path / "bs_lowvram_tgt.gguf";
    const auto tree_dft = tmp.path / "bs_lowvram_dft.gguf";
    {
        EnvRestore r_lv("GLIMMER_LOW_VRAM");
        EnvRestore r_ch("GLIMMER_PREFILL_CHUNK");
        EnvRestore r_tb("GLIMMER_TAPS_BF16");
        EnvRestore r_tr("GLIMMER_DFLASH_TREE");
        set_env_var("GLIMMER_LOW_VRAM", "1");
        unset_env_var("GLIMMER_PREFILL_CHUNK");
        unset_env_var("GLIMMER_TAPS_BF16");
        SynthTargetSpec ts;
        ts.n_layers = 5; ts.n_embd = 6656; ts.n_ff = 256; ts.n_head = 32; ts.n_kv = 2;
        ts.head_dim = 128; ts.vocab = 64; ts.sw_win = 16; ts.mat_type = 12;
        write_synthetic_target_gguf(tree_tgt, ts);
        SynthDraftSpec ds;
        ds.n_embd = 6656; ds.n_ff = 256; ds.n_head = 2; ds.n_kv = 2;
        ds.head_dim = 128; ds.vocab = 64; ds.sw_win = 16; ds.selector_rank = 256;
        write_synthetic_draft_gguf(tree_dft, ds);

        unset_env_var("GLIMMER_DFLASH_TREE");
        GlimmerEngine eng_lin(tree_tgt.string(), tree_dft.string(), 1, 128, KvMode::Fp16);
        CHECK_EQ(eng_lin.impl_->kMaxChunk, 256, "GLIMMER_LOW_VRAM=1 must select chunk=256");
        CHECK_TRUE(eng_lin.impl_->taps_bf16 && eng_lin.impl_->ws[0].taps_bf16 != nullptr && eng_lin.impl_->ws[0].taps == nullptr,
                   "GLIMMER_LOW_VRAM=1 must enable BF16 taps");
        std::vector<int32_t> pr = {1, 2, 3, 4, 5, 6, 7, 8};
        SampleOptions g; g.temperature = 0.0f;
        RunStats st_lin{};
        const auto out_lin = eng_lin.generate(pr, 8, g, false, st_lin);
        CHECK_EQ(out_lin.size(), size_t(8), "linear BF16 taps output len mismatch");

        set_env_var("GLIMMER_DFLASH_TREE", "1");
        GlimmerEngine eng_tree(tree_tgt.string(), tree_dft.string(), 1, 128, KvMode::Fp16);
        CHECK_TRUE(eng_tree.impl_->use_dflash_tree && eng_tree.impl_->use_kv_split &&
                   eng_tree.impl_->ws[0].kv_part_o != nullptr && eng_tree.impl_->taps_bf16,
                   "tree BF16 engine must have split-KV and BF16 taps active");
        RunStats st_tree{};
        const auto out_tree = eng_tree.generate(pr, 8, g, false, st_tree);
        CHECK_EQ(out_tree.size(), size_t(8), "GLIMMER_DFLASH_TREE=1 + GLIMMER_TAPS_BF16=1 output len mismatch");
        CHECK_TRUE(eng_tree.impl_->h_tree_parent[2] == 0 && eng_tree.impl_->h_tree_pos[2] == 1 &&
                   eng_tree.impl_->h_tree_mask[2] == 0x5u,
                   "GLIMMER_DFLASH_TREE=1 regression test must actually execute a tree round");
        for (size_t i = 0; i < out_lin.size(); ++i) {
            CHECK_EQ(out_tree[i], out_lin[i], "tree BF16 output must match linear BF16 at token " + std::to_string(i));
        }

        // Force non-identity compaction path {0, 2, 5} on engine's real ws[0].taps_bf16 and verify committed rows.
        auto& tw = eng_tree.impl_->ws[0];
        const int H = eng_tree.impl_->model.cfg.n_embd;
        const int row_elems = 5 * H;
        std::vector<__nv_bfloat16> h_src(static_cast<size_t>(16) * row_elems);
        for (int r = 0; r < 16; ++r) {
            const float val = static_cast<float>(r + 1) * 0.25f;
            const __nv_bfloat16 bval = __float2bfloat16(val);
            for (int c = 0; c < row_elems; c += 128) {
                h_src[static_cast<size_t>(r) * row_elems + c] = bval;
            }
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.taps_bf16, h_src.data(), h_src.size() * sizeof(__nv_bfloat16),
                                           cudaMemcpyHostToDevice, tw.stream));
        const int32_t nonid_path[3] = {0, 2, 5};
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.d_tree_path, nonid_path, sizeof(nonid_path),
                                           cudaMemcpyHostToDevice, tw.stream));
        const unsigned n_vec = static_cast<unsigned>(row_elems >> 3);
        kern::k_compact_tree_taps_bf16<<<(n_vec + 255u) / 256u, 256, 0, tw.stream>>>(
            tw.taps_bf16, tw.d_tree_path, H, 3);
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
        std::vector<__nv_bfloat16> h_got(static_cast<size_t>(3) * row_elems);
        GLIMMER_CUDA_CHECK(cudaMemcpy(h_got.data(), tw.taps_bf16, h_got.size() * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToHost));
        for (int i = 0; i < 3; ++i) {
            const int src_r = nonid_path[i];
            for (int c = 0; c < row_elems; c += 128) {
                const uint16_t exp_b = *reinterpret_cast<const uint16_t*>(&h_src[static_cast<size_t>(src_r) * row_elems + c]);
                const uint16_t got_b = *reinterpret_cast<const uint16_t*>(&h_got[static_cast<size_t>(i) * row_elems + c]);
                CHECK_EQ(got_b, exp_b, "engine BF16 non-identity tap compaction mismatch");
            }
        }

        // (g) DFlash mid-speculation cancellation: returning false from on_delta emits zero tail-loop tokens.
        int delta_calls = 0;
        size_t emitted_total = 0;
        RunStats st_cancel{};
        const auto out_cancel = eng_tree.generate(
            pr, 24, g, false, st_cancel,
            [&](const std::vector<int32_t>& chunk) -> bool {
                ++delta_calls;
                emitted_total += chunk.size();
                return delta_calls < 2; // cancel on first speculative step
            });
        CHECK_EQ(delta_calls, 2, "DFlash cancel test expected exactly 2 on_delta calls");
        CHECK_EQ(out_cancel.size(), emitted_total, "DFlash cancel must not emit extra tail-loop tokens");
        CHECK_TRUE(out_cancel.size() < 24, "DFlash cancel must stop before max_tokens");

        // (i1) Solo ignore_eos=1 on DFlash path continues past EOS/EOT
        const int orig_eos = eng_tree.impl_->model.cfg.eos_id;
        eng_tree.impl_->model.cfg.eos_id = out_lin[0];
        SampleOptions g_stop = g; g_stop.ignore_eos = false;
        RunStats st_e0{};
        const auto out_e0 = eng_tree.generate(pr, 8, g_stop, false, st_e0);
        CHECK_EQ(out_e0.size(), size_t(1), "DFlash ignore_eos=0 must stop on first-token EOS");
        SampleOptions g_ign = g; g_ign.ignore_eos = true;
        RunStats st_e1{};
        const auto out_e1 = eng_tree.generate(pr, 8, g_ign, false, st_e1);
        CHECK_EQ(out_e1.size(), size_t(8), "DFlash ignore_eos=1 must generate full max_tokens past EOS");
        eng_tree.impl_->model.cfg.eos_id = orig_eos;
    }

    // (e) Non-divisible capacity/batch KV safety + generate_batch mid-batch error isolation + load_vec rejection
    const auto ndiv_tgt = tmp.path / "bs_ndiv_tgt.gguf";
    {
        SynthTargetSpec ts;
        ts.n_layers = 4; ts.n_embd = 64; ts.n_ff = 128; ts.n_head = 2; ts.n_kv = 2;
        ts.head_dim = 128; ts.vocab = 64; ts.sw_win = 16; ts.mat_type = 1;
        write_synthetic_target_gguf(ndiv_tgt, ts);

        GlimmerEngine eng(ndiv_tgt.string(), "", 1, /*max_context=*/500, KvMode::Fp16,
                          false, 500, "", true, 0, "", 0, 0, 0, /*max_batch=*/6);
        // 500 / 6 = 83 -> 83*6 = 498 < 500; must allocate >= 500 full-attention rows.
        std::vector<int32_t> big_prompt(499, 1);
        SampleOptions g; g.temperature = 0.0f;
        RunStats st{};
        const auto out = eng.generate(big_prompt, 1, g, false, st);
        CHECK_EQ(out.size(), size_t(1), "non-divisible capacity/batch single-request 499+1 failed");

        // (i2) Solo ignore_eos=1 on non-DFlash path
        const int orig_eos = eng.impl_->model.cfg.eos_id;
        std::vector<int32_t> sp = {1, 2, 3, 4};
        RunStats st_probe{};
        const auto probe = eng.generate(sp, 6, g, false, st_probe);
        eng.impl_->model.cfg.eos_id = probe[0];
        SampleOptions g_stop = g; g_stop.ignore_eos = false;
        const auto s_e0 = eng.generate(sp, 6, g_stop, false, st_probe);
        CHECK_EQ(s_e0.size(), size_t(1), "solo ignore_eos=0 must stop on EOS");
        SampleOptions g_ign = g; g_ign.ignore_eos = true;
        const auto s_e1 = eng.generate(sp, 6, g_ign, false, st_probe);
        CHECK_EQ(s_e1.size(), size_t(6), "solo ignore_eos=1 must generate full max_tokens past EOS");
        eng.impl_->model.cfg.eos_id = orig_eos;

        // generate_batch mid-batch error isolation: oversized req 1 must fail before touching slot 0 cache
        std::mt19937_64 rng0(7);
        std::vector<int32_t> ph0;
        int32_t t0 = 0; int c0 = 0, f0 = 0; double pp0 = 0.0;
        std::vector<int32_t> p0 = {3, 4, 5, 6, 7};
        CHECK_TRUE(eng.prefill_slot(0, p0, 2, g, false, rng0, ph0, t0, c0, f0, pp0), "initial slot 0 prefill");
        const auto saved_p0 = eng.impl_->slot_states[0].cached_prompt;
        std::vector<BatchReq> bad_reqs(2);
        bad_reqs[0].slot = 0; bad_reqs[0].prompt_ids = {9, 10, 11}; bad_reqs[0].max_tokens = 2; bad_reqs[0].opts = g;
        bad_reqs[1].slot = 1; bad_reqs[1].prompt_ids = std::vector<int32_t>(200, 1); bad_reqs[1].max_tokens = 2; bad_reqs[1].opts = g;
        bool threw = false;
        try { (void)eng.generate_batch(bad_reqs); } catch (const std::exception&) { threw = true; }
        CHECK_TRUE(threw, "generate_batch must throw on oversized second request");
        CHECK_TRUE(eng.impl_->slot_states[0].cached_prompt == saved_p0 && !eng.impl_->slot_states[0].kv_corrupted,
                   "generate_batch preflight must leave slot 0 cache intact on mid-batch error");

        // (h) Explicit pos0 gap rejection & cross-slot invalidation
        GlimmerEngine eng_p0(ndiv_tgt.string(), "", 1, /*max_context=*/256, KvMode::Fp16,
                             false, 256, "", true, 0, "", 0, 0, 0, /*max_batch=*/2);
        std::vector<int32_t> short_p = {1, 2};
        eng_p0.prefill_tokens(short_p.data(), static_cast<int>(short_p.size()), 0);
        bool gap_threw = false;
        try {
            RunStats st_g{};
            (void)eng_p0.generate({3}, 2, g, false, st_g, nullptr, /*pos0_override=*/8);
        } catch (const std::exception&) { gap_threw = true; }
        CHECK_TRUE(gap_threw, "explicit pos0 > kv_valid_end must throw");

        std::vector<int32_t> solo_140(140, 1);
        eng_p0.prefill_tokens(solo_140.data(), static_cast<int>(solo_140.size()), 0);
        std::mt19937_64 rng1(9);
        std::vector<int32_t> ph1;
        int32_t t1 = 0; int c1 = 0, f1 = 0; double pp1 = 0.0;
        CHECK_TRUE(eng_p0.prefill_slot(1, {5, 6}, 2, g, false, rng1, ph1, t1, c1, f1, pp1),
                   "slot 1 overlapping solo extent should succeed");
        bool cross_threw = false;
        try {
            RunStats st_c{};
            (void)eng_p0.generate({3}, 2, g, false, st_c, nullptr, /*pos0_override=*/140);
        } catch (const std::exception&) { cross_threw = true; }
        CHECK_TRUE(cross_threw, "solo pos0=140 after overlapping slot 1 write must throw");

        // load_vec short-tensor rejection
        const auto bad_vec = tmp.path / "bs_short_norm.gguf";
        SynthTargetSpec bts = ts;
        bts.short_attn_norm = true;
        write_synthetic_target_gguf(bad_vec, bts);
        bool vec_threw = false;
        try { GlimmerEngine bad_eng(bad_vec.string(), "", 1, 128, KvMode::Fp16); } catch (const std::exception&) { vec_threw = true; }
        CHECK_TRUE(vec_threw, "load_vec must reject short attn_norm.weight");
    }

    // (f) Scalar Split-KV tree min_end_p SWA history check
    if (prop.major >= 7) {
        constexpr int n_head = 32, n_kv = 2, head_dim = 128, T = 4, pos0 = 2048, sw_win = 2048, kv_cap = 4096;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const size_t kv_elems = static_cast<size_t>(kv_cap) * n_kv * head_dim;
        std::vector<__half> hk(kv_elems, __float2half(0.0f)), hv(kv_elems, __float2half(0.0f));
        // Put a huge distinct signal at logical position 2 (required by row 2 at depth 1, dropped if tile used row0=2!)
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            hk[(static_cast<size_t>(2) * n_kv + kvh) * head_dim + 0] = __float2half(20.0f);
            hv[(static_cast<size_t>(2) * n_kv + kvh) * head_dim + 0] = __float2half(7.5f);
        }
        std::vector<float> hq(static_cast<size_t>(T) * n_head * head_dim, 0.0f);
        for (int r = 0; r < T; ++r) {
            for (int h = 0; h < n_head; ++h) hq[(static_cast<size_t>(r) * n_head + h) * head_dim + 0] = 10.0f;
        }
        const int32_t tree_pos[T] = {0, 1, 1, 2};
        const uint16_t tree_mask[T] = {0x1u, 0x3u, 0x5u, 0xBu};
        const int splits = 4;
        const size_t n_ml = static_cast<size_t>(T) * n_head * splits;
        DeviceBuf<__half> d_k(kv_elems), d_v(kv_elems);
        DeviceBuf<float> d_q(hq.size()), d_po(n_ml * head_dim), d_pm(n_ml), d_pl(n_ml), d_out(hq.size());
        DeviceBuf<int> d_pos(1), d_tp(T);
        DeviceBuf<uint16_t> d_tm(T);
        d_k.upload(hk); d_v.upload(hv); d_q.upload(hq);
        d_pos.upload(&pos0, 1); d_tp.upload(tree_pos, T); d_tm.upload(tree_mask, T);
        d_out.poison_nan();
        kern::k_gqa_attention_fp16_split_s1<2, false><<<dim3(n_kv, (T + 1) / 2, splits), 256>>>(
            d_q.ptr, d_k.ptr, d_v.ptr, d_po.ptr, d_pm.ptr, d_pl.ptr,
            d_pos.ptr, T, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale, splits, d_tp.ptr, d_tm.ptr);
        kern::k_gqa_attention_q8_split_s2<<<dim3(n_head, T), 128>>>(
            d_po.ptr, d_pm.ptr, d_pl.ptr, d_out.ptr, n_head, head_dim, splits);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_out.download();
        // Tree-branch idx=2 (row 2, depth 1) MUST see key pos=2 and output ~7.5f at d=0 (0.0f if dropped).
        const float r2_d0 = got[(static_cast<size_t>(2) * n_head + 0) * head_dim + 0];
        CHECK_TRUE(std::isfinite(r2_d0) && r2_d0 > 7.49f,
                   "Scalar Split-KV tree dropped valid SWA history at pos=2 (got " + std::to_string(r2_d0) + ")");
    }

    std::printf("[PASS] test_bugsquash_regressions\n");
}

static void test_swa_resume_ring_window(const TempDir& tmp) {
    EnvRestore r_ch("GLIMMER_PREFILL_CHUNK");
    set_env_var("GLIMMER_PREFILL_CHUNK", "256");

    const auto tgt_path = tmp.path / "swa_resume_tgt.gguf";
    SynthTargetSpec ts;
    ts.n_layers = 4;
    ts.n_embd = 64;
    ts.n_ff = 128;
    ts.n_head = 2;
    ts.n_kv = 2;
    ts.head_dim = 128;
    ts.vocab = 64;
    ts.sw_win = 64;
    ts.mat_type = 1;
    ts.seed = 0x51A00151ULL;
    write_synthetic_target_gguf(tgt_path, ts);

    GlimmerEngine eng(tgt_path.string(), "", 1, /*max_context=*/1024, KvMode::Fp16);
    CHECK_EQ(eng.impl_->kMaxChunk, 256, "swa_resume expects kMaxChunk=256");
    CHECK_EQ(eng.impl_->target_sw_win, 64, "swa_resume expects target_sw_win=64");
    CHECK_TRUE(eng.impl_->target_swa_ring_cap > 0, "swa_resume expects active SWA ring");
    CHECK_EQ(eng.impl_->target_swa_ring_cap, 512, "swa_resume expects ring cap 512 for win=64 chunk=256 ctx=1024");

    std::vector<int32_t> p600(600);
    for (size_t i = 0; i < p600.size(); ++i) {
        p600[i] = static_cast<int32_t>(1 + (i * 7) % 60);
    }
    std::vector<float> emb(static_cast<size_t>(4) * ts.n_embd, 0.0f);
    for (size_t i = 0; i < emb.size(); ++i) {
        emb[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f);
    }

    SampleOptions g;
    g.temperature = 0.0f;
    RunStats st{};

    // Pre-eviction (target_swa_oldest == 0): pos0 inside 1..sw_win-2 must NOT falsely throw.
    eng.prefill_tokens(p600.data(), 20, 0);
    CHECK_EQ(eng.impl_->target_swa_oldest, int64_t(0), "pre-eviction oldest must be 0");
    eng.prefill_tokens(p600.data() + 20, 10, 20);
    CHECK_EQ(eng.impl_->target_swa_oldest, int64_t(0), "pre-eviction prefill pos0=20 keeps oldest=0");
    eng.ingest_embeddings(emb.data(), 4, 30);
    CHECK_EQ(eng.impl_->target_swa_oldest, int64_t(0), "pre-eviction ingest pos0=30 keeps oldest=0");
    (void)eng.generate({p600[34], p600[35]}, 2, g, false, st, nullptr, /*pos0_override=*/34);
    eng.prefill_tokens(p600.data(), 62, 0);
    CHECK_EQ(eng.impl_->target_swa_oldest, int64_t(0), "pre-eviction pos0=62 keeps oldest=0");
    (void)eng.generate({p600[62]}, 1, g, false, st, nullptr, /*pos0_override=*/62);

    auto download_last_logits = [&]() -> std::vector<float> {
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(eng.impl_->ws[0].stream));
        std::vector<float> logits(static_cast<size_t>(ts.vocab));
        GLIMMER_CUDA_CHECK(cudaMemcpy(logits.data(), eng.impl_->ws[0].logits,
                                      logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return logits;
    };

    // Cold baseline logits for full 600-token prompt.
    RunStats st_cold{};
    const auto cold_tok = eng.generate(p600, 1, g, false, st_cold);
    CHECK_EQ(cold_tok.size(), size_t(1), "cold generate returned wrong length");
    const auto cold_logits = download_last_logits();
    check_all_finite(cold_logits, "swa_resume cold logits");

    // Post-eviction: 600 tokens over a 512-cell ring leaves target_swa_oldest = 88.
    eng.prefill_tokens(p600.data(), static_cast<int>(p600.size()), 0);
    CHECK_EQ(eng.impl_->target_swa_ring_cap, 512, "post-eviction ring cap");
    CHECK_EQ(eng.impl_->target_swa_oldest, int64_t(88), "post-eviction oldest must be 88");
    CHECK_EQ(eng.impl_->kv_valid_end, 600, "post-eviction kv_valid_end must be 600");

    // Out-of-window resume (pos0 = 150 -> earliest = 150 + 1 - 64 = 87 < 88) must throw.
    {
        bool threw = false;
        try { eng.prefill_tokens(p600.data() + 150, 1, 150); } catch (const std::exception&) { threw = true; }
        CHECK_TRUE(threw, "post-eviction out-of-window prefill_tokens(pos0=150) must throw");
    }
    {
        bool threw = false;
        try { eng.ingest_embeddings(emb.data(), 1, 150); } catch (const std::exception&) { threw = true; }
        CHECK_TRUE(threw, "post-eviction out-of-window ingest_embeddings(pos0=150) must throw");
    }
    {
        bool threw = false;
        try {
            RunStats st_bad{};
            (void)eng.generate({p600[150]}, 1, g, false, st_bad, nullptr, /*pos0_override=*/150);
        } catch (const std::exception&) { threw = true; }
        CHECK_TRUE(threw, "post-eviction out-of-window generate(pos0=150) must throw");
    }

    // In-window resume at pos0=580 must match cold prefill logits.
    const std::vector<int32_t> tail_20(p600.begin() + 580, p600.end());
    RunStats st_res{};
    const auto res_tok = eng.generate(tail_20, 1, g, false, st_res, nullptr, /*pos0_override=*/580);
    CHECK_EQ(res_tok.size(), size_t(1), "in-window generate returned wrong length");
    const auto res_logits = download_last_logits();
    check_all_finite(res_logits, "swa_resume in-window logits");

    float max_diff = 0.0f;
    float top1 = -std::numeric_limits<float>::infinity();
    float top2 = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < ts.vocab; ++i) {
        const float d = std::fabs(res_logits[i] - cold_logits[i]);
        if (d > max_diff) max_diff = d;
        const float v = cold_logits[i];
        if (v >= top1) { top2 = top1; top1 = v; }
        else if (v > top2) { top2 = v; }
    }
    CHECK_TRUE(max_diff <= 1e-2f,
               "in-window SWA resume logits drifted from cold prefill (max_diff=" + std::to_string(max_diff) + ")");
    if (top1 - top2 > 2e-2f) {
        CHECK_EQ(res_tok[0], cold_tok[0], "in-window SWA resume greedy token mismatch");
    }

    // Exact boundary pos0=151 (earliest = 151 + 1 - 64 = 88 >= 88) must succeed for all three entry points.
    eng.prefill_tokens(p600.data(), static_cast<int>(p600.size()), 0);
    CHECK_EQ(eng.impl_->target_swa_oldest, int64_t(88), "re-prefill oldest must be 88");
    eng.prefill_tokens(p600.data() + 151, 1, 151);
    eng.ingest_embeddings(emb.data(), 1, 151);
    RunStats st_edge{};
    (void)eng.generate({p600[151]}, 1, g, false, st_edge, nullptr, /*pos0_override=*/151);

    std::printf("[PASS] test_swa_resume_ring_window (max_diff=%.6g)\n", static_cast<double>(max_diff));
}

static void check_zero_ulp_bits(const std::vector<float>& a, const std::vector<float>& b,
                                const std::string& label) {
    CHECK_EQ(a.size(), b.size(), label + " size mismatch");
    check_all_finite(a, (label + " lhs").c_str());
    check_all_finite(b, (label + " rhs").c_str());
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) {
            std::ostringstream oss;
            oss << label << " 0-ULP mismatch at idx=" << i
                << " a=" << a[i] << " (0x" << std::hex << ua << ")"
                << " b=" << b[i] << " (0x" << ub << std::dec << ")";
            throw TestFailure(oss.str());
        }
    }
}

static int argmax_logit(const std::vector<float>& logits) {
    CHECK_TRUE(!logits.empty(), "argmax_logit requires non-empty logits");
    int best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) best = static_cast<int>(i);
    }
    return best;
}

static std::vector<float> download_engine_logits(GlimmerEngine& eng, int vocab_size) {
    auto& w = eng.impl_->ws[0];
    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
    std::vector<float> logits(static_cast<size_t>(vocab_size));
    GLIMMER_CUDA_CHECK(cudaMemcpy(logits.data(), w.logits,
                                  logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return logits;
}

static void test_zero_ulp_determinism_and_graph_parity(const TempDir& tmp) {
    SynthTargetSpec spec;
    spec.n_layers = 4;
    spec.n_embd = 256;
    spec.n_ff = 512;
    spec.n_head = 2;
    spec.n_kv = 2;
    spec.head_dim = 128;
    spec.vocab = 256;
    spec.sw_win = 16;
    spec.mat_type = 8; // Q8_0
    spec.seed = 0x20260000ULL;
    const auto p = tmp.path / "target_zero_ulp.gguf";
    write_synthetic_target_gguf(p, spec);

    const std::vector<int32_t> prefix = {2, 11, 23, 37, 53, 71, 89, 107, 131, 149, 173, 199};
    const int32_t tok_next = 42;
    const int pos_next = static_cast<int>(prefix.size());

    auto run_eager_once = [&](GlimmerEngine& eng) -> std::vector<float> {
        eng.prefill_tokens(prefix.data(), static_cast<int>(prefix.size()), 0);
        eng.impl_->forward_target(&tok_next, 1, pos_next, true, false, /*allow_graph=*/false);
        return download_engine_logits(eng, spec.vocab);
    };

    // Subcheck A: Run-to-run 0-ULP determinism across two fresh engines (Fp16).
    std::vector<float> ref_static_fp16;
    {
        GlimmerLaunchConfig cfg;
        cfg.target_gguf = p.string();
        cfg.gpus = 1;
        cfg.max_context = 256;
        cfg.kv_mode = KvMode::Fp16;
        GlimmerEngine eng_a(cfg);
        GlimmerEngine eng_b(cfg);
        const auto logits_a = run_eager_once(eng_a);
        const auto logits_b = run_eager_once(eng_b);
        check_zero_ulp_bits(logits_a, logits_b, "run-to-run determinism (Fp16)");
        ref_static_fp16 = logits_a;

        // Subcheck D: GlimmerLaunchConfig ctor vs legacy positional ctor (0-ULP).
        GlimmerEngine eng_legacy(p.string(), "", 1, 256, KvMode::Fp16);
        const auto logits_legacy = run_eager_once(eng_legacy);
        check_zero_ulp_bits(logits_a, logits_legacy, "GlimmerLaunchConfig vs legacy ctor (Fp16)");
        CHECK_EQ(argmax_logit(logits_a), argmax_logit(logits_legacy),
                 "GlimmerLaunchConfig vs legacy ctor argmax mismatch");
    }

    // Subcheck B: Eager vs CUDA Graph graph_t1 capture & replay 0-ULP parity (Fp16 + Q8_0).
    for (KvMode kvm : {KvMode::Fp16, KvMode::Q8_0}) {
        const std::string tag = (kvm == KvMode::Fp16) ? "Fp16" : "Q8_0";
        GlimmerLaunchConfig cfg;
        cfg.target_gguf = p.string();
        cfg.gpus = 1;
        cfg.max_context = 256;
        cfg.kv_mode = kvm;
        GlimmerEngine eng(cfg);
        eng.prefill_tokens(prefix.data(), static_cast<int>(prefix.size()), 0);
        eng.impl_->forward_target(&tok_next, 1, pos_next, true, false, /*allow_graph=*/false);
        const auto logits_eager = download_engine_logits(eng, spec.vocab);

        eng.impl_->forward_target(&tok_next, 1, pos_next, true, false, /*allow_graph=*/true);
        CHECK_TRUE(eng.impl_->graph_t1 != nullptr,
                   "graph_t1 must be captured for 0-ULP parity (" + tag + ")");
        const auto logits_cap = download_engine_logits(eng, spec.vocab);

        eng.impl_->forward_target(&tok_next, 1, pos_next, true, false, /*allow_graph=*/true);
        const auto logits_rep = download_engine_logits(eng, spec.vocab);

        check_zero_ulp_bits(logits_eager, logits_cap, "eager vs graph_t1 capture (" + tag + ")");
        check_zero_ulp_bits(logits_eager, logits_rep, "eager vs graph_t1 replay (" + tag + ")");
    }

    // Subcheck C: Static KV vs Elastic VMM 0-ULP parity (Fp16).
    {
        GlimmerLaunchConfig cfg_el;
        cfg_el.target_gguf = p.string();
        cfg_el.gpus = 1;
        cfg_el.max_context = 256;
        cfg_el.kv_mode = KvMode::Fp16;
        cfg_el.elastic = true;
        cfg_el.kv_init_tokens = 64;
        GlimmerEngine eng_el(cfg_el);
        const auto logits_el = run_eager_once(eng_el);
        check_zero_ulp_bits(ref_static_fp16, logits_el, "static KV vs elastic VMM (Fp16)");
        CHECK_EQ(argmax_logit(ref_static_fp16), argmax_logit(logits_el),
                 "static KV vs elastic VMM argmax mismatch");
    }

    std::printf("[PASS] test_zero_ulp_determinism_and_graph_parity (0-ULP bit-exact)\n");
}

// ============================================================================
// Bucket A quick-validation tests:
//   - SWA ring right-sizing (2047/2048/2049/2559/2560/4096 wrap boundaries, 0-ULP)
//   - Q4_K exact split-metadata + XOR-swizzled sqs (0-ULP)
//   - IQ2/IQ3 grid modes 0 (staged) / 1 (split u32 SMEM) / 2 (direct __ldg) (0-ULP)
//   - Q4_0/Q5_0 fused S2/gate + sampled-batch sync consolidation (exact lossless)
// ============================================================================
} // namespace

static __global__ void k_test_sw_wrap_kernel(const int* __restrict__ pos_in, int n, int kv_cap,
                                             int* __restrict__ out_fast, int* __restrict__ out_add) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i >= n) return;
    const int p = pos_in[i];
    const int mask = kern::sw_pow2_mask(kv_cap);
    out_fast[i] = kern::sw_slot_fast(p, kv_cap, mask);
    const int base = (p >= 13) ? (p - 13) : 0;
    const int off = p - base;
    const int bslot = kern::sw_slot_fast(base, kv_cap, mask);
    out_add[i] = kern::sw_slot_add(bslot, off, kv_cap, mask);
}

namespace {

static void test_swa_ring_tight_boundaries(const TempDir& tmp) {
    // 1) Ring capacity math: tight 256-row multiple vs default pow2.
    {
        int a = 0, r = 0;
        GlimmerEngine::Impl::compute_swa_ring_caps(32768, 2048, 256, a, r, false);
        CHECK_EQ(r, 4096, "default pow2 ring cap for chunk=256");
        GlimmerEngine::Impl::compute_swa_ring_caps(32768, 2048, 256, a, r, true);
        CHECK_EQ(r, 2304, "tight ring cap for chunk=256");
        GlimmerEngine::Impl::compute_swa_ring_caps(32768, 2048, 512, a, r, true);
        CHECK_EQ(r, 2560, "tight ring cap for chunk=512");
        GlimmerEngine::Impl::compute_swa_ring_caps(32768, 2048, 1024, a, r, true);
        CHECK_EQ(r, 3072, "tight ring cap for chunk=1024");
    }

    // 2) Device kernel check for sw_slot_fast / sw_slot_add across wrap boundaries.
    const std::vector<int> positions = {
        0, 1, 2047, 2048, 2049, 2303, 2304, 2305,
        2559, 2560, 2561, 3071, 3072, 3073, 4095, 4096, 4097,
        2560 * 5 + 2559, 2560 * 5 + 2560, 3072 * 4 + 3071, 3072 * 4 + 3072
    };
    const int n = static_cast<int>(positions.size());
    DeviceBuf<int> d_pos(n), d_fast(n), d_add(n);
    d_pos.upload(positions);
    for (int kv_cap : {2048, 2304, 2560, 3072, 4096}) {
        k_test_sw_wrap_kernel<<<1, 64>>>(d_pos.ptr, n, kv_cap, d_fast.ptr, d_add.ptr);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        const auto got_fast = d_fast.download();
        const auto got_add = d_add.download();
        for (int i = 0; i < n; ++i) {
            const int ref = positions[i] % kv_cap;
            CHECK_EQ(got_fast[i], ref, "sw_slot_fast mismatch cap=" + std::to_string(kv_cap) +
                                           " pos=" + std::to_string(positions[i]));
            CHECK_EQ(got_add[i], ref, "sw_slot_add mismatch cap=" + std::to_string(kv_cap) +
                                          " pos=" + std::to_string(positions[i]));
        }
    }

    // 3) End-to-end 0-ULP parity across 2047/2048/2049/2559/2560/4096 prompts (chunk=512 -> cap=2560 vs 4096).
    EnvRestore r_ch("GLIMMER_PREFILL_CHUNK");
    EnvRestore r_tight("GLIMMER_SWA_RING_TIGHT");
    set_env_var("GLIMMER_PREFILL_CHUNK", "512");

    SynthTargetSpec spec;
    spec.n_layers = 4;
    spec.n_embd = 64;
    spec.n_ff = 128;
    spec.n_head = 2;
    spec.n_kv = 2;
    spec.head_dim = 128;
    spec.vocab = 64;
    spec.sw_win = 2048;
    spec.mat_type = 1;
    const auto p = tmp.path / "swa_tight_4l.gguf";
    write_synthetic_target_gguf(p, spec);

    set_env_var("GLIMMER_SWA_RING_TIGHT", "0");
    GlimmerEngine eng_pow2(p.string(), "", 1, 8192, KvMode::Fp16);
    CHECK_EQ(eng_pow2.impl_->target_swa_ring_cap, 4096, "baseline ring_cap must be 4096");

    set_env_var("GLIMMER_SWA_RING_TIGHT", "1");
    GlimmerEngine eng_tight(p.string(), "", 1, 8192, KvMode::Fp16);
    CHECK_EQ(eng_tight.impl_->target_swa_ring_cap, 2560, "tight ring_cap must be 2560 at chunk=512");

    for (int plen : {2047, 2048, 2049, 2559, 2560, 4096}) {
        std::vector<int32_t> prompt(plen);
        for (int i = 0; i < plen; ++i) prompt[i] = (i * 7 + 3) % spec.vocab;
        eng_pow2.prefill_tokens(prompt.data(), plen, 0);
        eng_tight.prefill_tokens(prompt.data(), plen, 0);
        const int32_t probe = 11;
        eng_pow2.impl_->forward_target(&probe, 1, plen, true, false, false);
        eng_tight.impl_->forward_target(&probe, 1, plen, true, false, false);
        const auto l_pow2 = download_engine_logits(eng_pow2, spec.vocab);
        const auto l_tight = download_engine_logits(eng_tight, spec.vocab);
        check_zero_ulp_bits(l_pow2, l_tight, "SWA tight 2560 vs pow2 4096 plen=" + std::to_string(plen));
    }
    std::printf("[PASS] test_swa_ring_tight_boundaries (0-ULP bit-exact)\n");
}

static void test_q4k_gm_zero_ulp(const cudaDeviceProp& prop) {
    if (prop.major < 8) {
        std::printf("[SKIP] test_q4k_gm_zero_ulp (requires sm_80+)\n");
        return;
    }
    constexpr int K = 512, N = 256, T_max = 16;
    const int nb32 = K / 32;
    std::mt19937 rng(20261222u);
    std::vector<float> hx(static_cast<size_t>(T_max) * K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : hx) v = dist(rng);

    DeviceBuf<float> dx(hx.size());
    DeviceBuf<uint8_t> dq(static_cast<size_t>(T_max) * nb32 * sizeof(kern::Q81BlockRaw));
    dx.upload(hx);
    kern::k_quantize_q8_1<<<static_cast<unsigned>((hx.size() + 255) / 256), 256>>>(
        dx.ptr, reinterpret_cast<kern::Q81BlockRaw*>(dq.ptr), static_cast<int>(hx.size()));
    GLIMMER_CUDA_CHECK(cudaGetLastError());

    auto fill_rand_bytes = [&](std::vector<uint8_t>& buf) {
        for (uint8_t& b : buf) b = static_cast<uint8_t>(rng() & 0xFFu);
    };

    // 1) Q4_K exact split-metadata + XOR-swizzled sqs (0-ULP vs baseline).
    {
        const size_t wbytes = static_cast<size_t>(N) * (K / 256) * 144u;
        std::vector<uint8_t> hw(wbytes);
        fill_rand_bytes(hw);
        // Set safe finite positive FP16 d/dmin in every 144B block.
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
        for (int T : {4, 8, 12, 16}) {
            for (int bm : {32, 64}) {
                y_ref.poison_nan(); y_got.poison_nan();
                CHECK_TRUE(tc16::launch_tc16_wide(12, dw.ptr, dq.ptr, y_ref.ptr, K, N, T, 0, bm, false),
                           "q4k wide baseline launch failed");
                CHECK_TRUE(tc16::launch_tc16_wide(12, dw.ptr, dq.ptr, y_got.ptr, K, N, T, 0, bm, true),
                           "q4k wide gm launch failed");
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                auto ref_h = y_ref.download();
                auto got_h = y_got.download();
                ref_h.resize(static_cast<size_t>(T) * N);
                got_h.resize(static_cast<size_t>(T) * N);
                check_zero_ulp_bits(ref_h, got_h, "q4k_wide_gm T=" + std::to_string(T) + " bm=" + std::to_string(bm));
            }
            y_ref.poison_nan(); y_got.poison_nan();
            CHECK_TRUE(tc16::launch_tc16_q4k_splitk(dw.ptr, dq.ptr, y_ref.ptr, scratch.ptr, scratch.count, K, N, T, 0, 16, 4, false),
                       "q4k splitk baseline launch failed");
            CHECK_TRUE(tc16::launch_tc16_q4k_splitk(dw.ptr, dq.ptr, y_got.ptr, scratch.ptr, scratch.count, K, N, T, 0, 16, 4, true),
                       "q4k splitk gm launch failed");
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
            auto ref_h = y_ref.download();
            auto got_h = y_got.download();
            ref_h.resize(static_cast<size_t>(T) * N);
            got_h.resize(static_cast<size_t>(T) * N);
            check_zero_ulp_bits(ref_h, got_h, "q4k_splitk_gm T=" + std::to_string(T));
        }
    }

    std::printf("[PASS] test_q4k_gm_zero_ulp (0-ULP bit-exact)\n");
}

static void test_kvq_fuse_and_batch_sync_consolidate(const TempDir& tmp) {
    // 1) Sampled-batch host-sync consolidation exact token parity (Fp16 + Q8_0).
    {
        SynthTargetSpec spec;
        spec.n_layers = 4;
        spec.n_embd = 256;
        spec.n_ff = 512;
        spec.n_head = 32;
        spec.n_kv = 2;
        spec.head_dim = 128;
        spec.vocab = 64;
        spec.sw_win = 32;
        spec.mat_type = 1;
        const auto p = tmp.path / "batch_sync_4l.gguf";
        write_synthetic_target_gguf(p, spec);

        std::vector<std::vector<int32_t>> prompts(4);
        for (int i = 0; i < 4; ++i) {
            prompts[i].resize(6 + i * 2);
            for (size_t j = 0; j < prompts[i].size(); ++j) {
                prompts[i][j] = static_cast<int32_t>((i * 11 + j * 5 + 1) % spec.vocab);
            }
        }
        std::vector<SampleOptions> opts(4);
        opts[0].temperature = 0.0f;
        opts[1].temperature = 0.8f; opts[1].top_k = 16; opts[1].top_p = 0.9f; opts[1].seed = 123;
        opts[2].temperature = 0.0f; opts[2].penalty_repeat = 1.4f; opts[2].penalty_freq = 0.25f; opts[2].penalty_present = 0.15f; opts[2].penalty_last_n = 16; opts[2].seed = 77;
        opts[3].temperature = 0.7f; opts[3].top_k = 32; opts[3].penalty_repeat = 1.3f; opts[3].penalty_last_n = 8; opts[3].seed = 999;

        EnvRestore r_bs("GLIMMER_BATCH_SYNC_CONSOLIDATE");
        for (KvMode kv : {KvMode::Fp16, KvMode::Q8_0}) {
            std::vector<BatchReq> reqs(4);
            for (int i = 0; i < 4; ++i) {
                reqs[i].slot = i; reqs[i].prompt_ids = prompts[i];
                reqs[i].max_tokens = 8; reqs[i].opts = opts[i]; reqs[i].reuse_prefix = false;
            }
            set_env_var("GLIMMER_BATCH_SYNC_CONSOLIDATE", "0");
            GlimmerEngine eng_ref(p.string(), "", 1, 512, kv, false, 512, "", true, 0, "", 0, 0, 0, 4);
            const auto res_ref = eng_ref.generate_batch(reqs);
            set_env_var("GLIMMER_BATCH_SYNC_CONSOLIDATE", "1");
            GlimmerEngine eng_opt(p.string(), "", 1, 512, kv, false, 512, "", true, 0, "", 0, 0, 0, 4);
            const auto res_opt = eng_opt.generate_batch(reqs);
            for (int i = 0; i < 4; ++i) {
                CHECK_TRUE(res_ref[i].ids == res_opt[i].ids, "batch_sync_consolidate mismatch slot " + std::to_string(i));
            }
        }
    }

    // 2) Q4_0/Q5_0 fused S2/gate parity vs unfused (exact Q8_1 path).
    {
        SynthTargetSpec spec;
        spec.n_layers = 4;
        spec.n_embd = 256;
        spec.n_ff = 512;
        spec.n_head = 32;
        spec.n_kv = 2;
        spec.head_dim = 128;
        spec.vocab = 64;
        spec.sw_win = 32;
        spec.mat_type = 12; // Q4_K so can_fuse_wo is eligible
        const auto p = tmp.path / "kvq_s2_4l.gguf";
        write_synthetic_target_gguf(p, spec);
        std::vector<int32_t> prompt(24);
        for (int i = 0; i < 24; ++i) prompt[i] = (i * 3 + 1) % spec.vocab;
        EnvRestore r_kf("GLIMMER_KVQ_FUSE_S2_GATE");
        for (KvMode kv : {KvMode::Q5_0, KvMode::Q4_0}) {
            set_env_var("GLIMMER_KVQ_FUSE_S2_GATE", "0");
            GlimmerEngine eng_ref(p.string(), "", 1, 256, kv);
            eng_ref.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), 0);
            const int32_t probe[4] = {1, 2, 3, 4};
            eng_ref.impl_->forward_target(probe, 4, 24, true, false, false);
            const auto l_ref = download_engine_logits(eng_ref, spec.vocab);

            set_env_var("GLIMMER_KVQ_FUSE_S2_GATE", "1");
            GlimmerEngine eng_opt(p.string(), "", 1, 256, kv);
            eng_opt.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), 0);
            eng_opt.impl_->forward_target(probe, 4, 24, true, false, false);
            const auto l_opt = download_engine_logits(eng_opt, spec.vocab);
            check_zero_ulp_bits(l_ref, l_opt, std::string("kvq_fuse_s2_gate ") + (kv == KvMode::Q5_0 ? "Q5_0" : "Q4_0"));
        }
    }
    std::printf("[PASS] test_kvq_fuse_and_batch_sync_consolidate (0-ULP / exact lossless)\n");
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
                    kern::k_gqa_attention_q8_split_s2<<<dim3(n_head, T), 128>>>(
                        d_po.ptr, d_pm.ptr, d_pl.ptr, d_out_ref.ptr, n_head, head_dim, splits);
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
                    kern::k_gqa_attention_q8_split_s2<<<dim3(n_head, T), 128>>>(
                        d_po.ptr, d_pm.ptr, d_pl.ptr, d_out_tc.ptr, n_head, head_dim, splits);
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());

                    check_obs_parity(d_out_ref.download(), d_out_tc.download(), 5e-3, 1e-3, 0.99995,
                                     std::string("kvq_tc_split_s1 ") + (is_q5 ? "Q5_0" : "Q4_0") +
                                     " pos0=" + std::to_string(c.pos0) + " cap=" + std::to_string(c.kv_cap) +
                                     " T=" + std::to_string(T) + " sp=" + std::to_string(splits));
                }
            }

            if (is_q5) {
                constexpr int Tp = 24;
                std::vector<float> h_qp(static_cast<size_t>(Tp) * n_head * head_dim);
                for (float& x : h_qp) x = rng.uniform(-0.5f, 0.5f);
                DeviceBuf<float> d_qp(h_qp.size());
                d_qp.upload(h_qp);
                DeviceBuf<float> d_pref_ref(h_qp.size()), d_pref_got(h_qp.size());
                d_pref_ref.poison_nan(); d_pref_got.poison_nan();
                kern::k_gqa_flash_tc_prefill_kvq<true><<<dim3((Tp + 3) / 4, n_kv), 128>>>(
                    d_qp.ptr, d_ck.ptr, d_cv.ptr, d_pref_ref.ptr, d_pos.ptr,
                    Tp, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, scale);
                kern::k_gqa_flash_tc_prefill_kvq_q8t_async<true><<<dim3((Tp + 7) / 8, n_kv), 256>>>(
                    d_qp.ptr, d_ck.ptr, d_cv.ptr, d_pref_got.ptr, d_pos.ptr,
                    Tp, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, scale);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                check_obs_parity(d_pref_ref.download(), d_pref_got.download(), 5e-3, 1e-3, 0.99995,
                                 "prefill_kvq_q8t_async<true> cap=" + std::to_string(c.kv_cap));
            }
        }
    }

    // End-to-end 4-layer GlimmerEngine check with GLIMMER_KVQ_TC_SPLIT=1 + GLIMMER_KVQ_FUSE_S2_GATE=1.
    TempDir tmp_e2e("kvq_tc");
    SynthTargetSpec spec;
    spec.n_layers = 4;
    spec.n_embd = 256;
    spec.n_ff = 512;
    spec.n_head = 32;
    spec.n_kv = 2;
    spec.head_dim = 128;
    spec.vocab = 64;
    spec.sw_win = 32;
    spec.mat_type = 12;
    const auto p = tmp_e2e.path / "kvq_tc_4l.gguf";
    write_synthetic_target_gguf(p, spec);
    std::vector<int32_t> prompt(24);
    for (int i = 0; i < 24; ++i) prompt[i] = (i * 3 + 1) % spec.vocab;
    EnvRestore r_q8tc("GLIMMER_KV_TC_SPLIT");
    EnvRestore r_tc("GLIMMER_KVQ_TC_SPLIT");
    EnvRestore r_kf("GLIMMER_KVQ_FUSE_S2_GATE");
    auto log_obs_stats = [](const std::vector<float>& ref, const std::vector<float>& got, const char* tag) {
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
        std::printf("  [e2e %s] max_abs=%.6f rms=%.6f cos=%.6f argmax=%d/%d\n",
                    tag, max_abs, rms, cos, argmax_logit(ref), argmax_logit(got));
    };
    {
        set_env_var("GLIMMER_KV_TC_SPLIT", "0");
        set_env_var("GLIMMER_KVQ_TC_SPLIT", "0");
        set_env_var("GLIMMER_KVQ_FUSE_S2_GATE", "0");
        GlimmerEngine eng_ref(p.string(), "", 1, 256, KvMode::Q8_0);
        eng_ref.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), 0);
        const int32_t probe[4] = {1, 2, 3, 4};
        eng_ref.impl_->forward_target(probe, 4, 24, true, false, false);
        const auto l_ref = download_engine_logits(eng_ref, spec.vocab);

        set_env_var("GLIMMER_KV_TC_SPLIT", "1");
        GlimmerEngine eng_opt(p.string(), "", 1, 256, KvMode::Q8_0);
        eng_opt.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), 0);
        eng_opt.impl_->forward_target(probe, 4, 24, true, false, false);
        const auto l_opt = download_engine_logits(eng_opt, spec.vocab);
        log_obs_stats(l_ref, l_opt, "Q8_0_ship_tc");
    }
    set_env_var("GLIMMER_KV_TC_SPLIT", "1");
    for (KvMode kv : {KvMode::Q5_0, KvMode::Q4_0}) {
        set_env_var("GLIMMER_KVQ_TC_SPLIT", "0");
        set_env_var("GLIMMER_KVQ_FUSE_S2_GATE", "0");
        GlimmerEngine eng_ref(p.string(), "", 1, 256, kv);
        eng_ref.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), 0);
        const int32_t probe[4] = {1, 2, 3, 4};
        eng_ref.impl_->forward_target(probe, 4, 24, true, false, false);
        const auto l_ref = download_engine_logits(eng_ref, spec.vocab);

        set_env_var("GLIMMER_KVQ_TC_SPLIT", "1");
        set_env_var("GLIMMER_KVQ_FUSE_S2_GATE", "1");
        GlimmerEngine eng_opt(p.string(), "", 1, 256, kv);
        eng_opt.prefill_tokens(prompt.data(), static_cast<int>(prompt.size()), 0);
        eng_opt.impl_->forward_target(probe, 4, 24, true, false, false);
        const auto l_opt = download_engine_logits(eng_opt, spec.vocab);
        const char* tag = (kv == KvMode::Q5_0) ? "Q5_0_kvq_tc" : "Q4_0_kvq_tc";
        log_obs_stats(l_ref, l_opt, tag);
        check_obs_parity(l_ref, l_opt, 0.15, 0.05, 0.9995,
                         std::string("e2e kvq_tc_split ") + (kv == KvMode::Q5_0 ? "Q5_0" : "Q4_0"));
        CHECK_EQ(argmax_logit(l_ref), argmax_logit(l_opt),
                 std::string("e2e kvq_tc_split argmax mismatch ") + (kv == KvMode::Q5_0 ? "Q5_0" : "Q4_0"));
    }
    std::printf("[PASS] test_kvq_tc_split_s1_parity (observable parity)\n");
}

static uint16_t test_f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static void write_test_bmp24(const std::filesystem::path& path, int w, int h, SplitMix64& rng) {
    const uint32_t row_stride = ((static_cast<uint32_t>(w) * 3u) + 3u) & ~3u;
    const uint32_t pix_bytes = row_stride * static_cast<uint32_t>(h);
    const uint32_t file_size = 54u + pix_bytes;
    std::vector<uint8_t> buf(file_size, 0);
    buf[0] = 'B'; buf[1] = 'M';
    std::memcpy(buf.data() + 2, &file_size, 4);
    const uint32_t off = 54u, dib = 40u;
    std::memcpy(buf.data() + 10, &off, 4);
    std::memcpy(buf.data() + 14, &dib, 4);
    std::memcpy(buf.data() + 18, &w, 4);
    std::memcpy(buf.data() + 22, &h, 4);
    const uint16_t planes = 1u, bpp = 24u;
    std::memcpy(buf.data() + 26, &planes, 2);
    std::memcpy(buf.data() + 28, &bpp, 2);
    std::memcpy(buf.data() + 34, &pix_bytes, 4);
    for (int y = 0; y < h; ++y) {
        uint8_t* row = buf.data() + 54u + static_cast<size_t>(y) * row_stride;
        for (int x = 0; x < w * 3; ++x) {
            row[x] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
    }
    std::ofstream f(path, std::ios::binary);
    CHECK_TRUE(f.good(), "failed to open test BMP");
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    CHECK_TRUE(f.good(), "failed to write test BMP");
}

static void test_vision_gpu_parity(const TempDir& tmp, const cudaDeviceProp& prop) {
    if (prop.major < 8) {
        std::printf("[SKIP] test_vision_gpu_parity (requires sm_80+ BF16 cuBLAS)\n");
        return;
    }
    constexpr int image_size = 64, patch_size = 4, merge_size = 2;
    constexpr int H = 32, I = 64, L = 4, n_head = 4, mm_hid = 32, proj_dim = 48;
    constexpr float eps = 1e-5f;
    const uint64_t P = patch_size;
    const uint64_t grid = image_size / patch_size;
    const uint64_t pos_n = grid * grid;
    const uint64_t merged_dim = static_cast<uint64_t>(merge_size * merge_size) * H;

    SplitMix64 rng(0x1234abcdULL);
    auto rand_f32 = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (float& x : v) x = rng.uniform(-sc, sc);
        return v;
    };
    auto rand_bf16 = [&](size_t n, float sc) {
        std::vector<uint16_t> v(n);
        for (uint16_t& x : v) x = test_f32_to_bf16_rn(rng.uniform(-sc, sc));
        return v;
    };
    auto ones_f32 = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = 1.0f + rng.uniform(-0.05f, 0.05f);
        return v;
    };

    GgufWriter gw;
    gw.add_u32("clip.vision.image_size", image_size);
    gw.add_u32("clip.vision.patch_size", patch_size);
    gw.add_u32("clip.vision.spatial_merge_size", merge_size);
    gw.add_u32("clip.vision.embedding_length", H);
    gw.add_u32("clip.vision.feed_forward_length", I);
    gw.add_u32("clip.vision.block_count", L);
    gw.add_u32("clip.vision.attention.head_count", n_head);
    gw.add_u32("clip.vision.projection_dim", proj_dim);
    gw.add_f32("clip.vision.attention.layer_norm_epsilon", eps);
    gw.add_f32_array("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    gw.add_f32_array("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    auto add_bf16 = [&](const std::string& name, const std::vector<uint64_t>& dims, const std::vector<uint16_t>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
        std::memcpy(raw.data(), vals.data(), raw.size());
        gw.add_tensor(name, dims, 30u, raw);
    };
    auto add_f32 = [&](const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        gw.add_tensor(name, dims, 0u, raw);
    };
    add_f32("v.patch_embd.weight", {P, P, 3u, H}, rand_f32(static_cast<size_t>(P * P * 3u * H), 0.1f));
    add_f32("v.position_embd.weight", {H, pos_n}, rand_f32(static_cast<size_t>(pos_n * H), 0.05f));
    add_f32("v.pre_ln.weight", {H}, ones_f32(H));
    add_f32("v.pre_ln.bias", {H}, rand_f32(H, 0.02f));
    add_f32("v.post_ln.weight", {H}, ones_f32(H));
    add_f32("v.post_ln.bias", {H}, rand_f32(H, 0.02f));
    add_bf16("mm.0.weight", {merged_dim, mm_hid}, rand_bf16(static_cast<size_t>(merged_dim * mm_hid), 0.08f));
    add_bf16("mm.1.weight", {mm_hid, mm_hid}, rand_bf16(static_cast<size_t>(mm_hid * mm_hid), 0.08f));
    add_bf16("mm.2.weight", {mm_hid, proj_dim}, rand_bf16(static_cast<size_t>(mm_hid * proj_dim), 0.08f));
    for (int l = 0; l < L; ++l) {
        const std::string pfx = "v.blk." + std::to_string(l) + ".";
        add_f32(pfx + "ln1.weight", {H}, ones_f32(H));
        add_f32(pfx + "ln1.bias", {H}, rand_f32(H, 0.02f));
        add_f32(pfx + "ln2.weight", {H}, ones_f32(H));
        add_f32(pfx + "ln2.bias", {H}, rand_f32(H, 0.02f));
        add_bf16(pfx + "attn_q.weight", {H, H}, rand_bf16(H * H, 0.1f));
        add_f32(pfx + "attn_q.bias", {H}, rand_f32(H, 0.02f));
        add_bf16(pfx + "attn_k.weight", {H, H}, rand_bf16(H * H, 0.1f));
        add_f32(pfx + "attn_k.bias", {H}, rand_f32(H, 0.02f));
        add_bf16(pfx + "attn_v.weight", {H, H}, rand_bf16(H * H, 0.1f));
        add_f32(pfx + "attn_v.bias", {H}, rand_f32(H, 0.02f));
        add_bf16(pfx + "attn_out.weight", {H, H}, rand_bf16(H * H, 0.1f));
        add_f32(pfx + "attn_out.bias", {H}, rand_f32(H, 0.02f));
        add_bf16(pfx + "ffn_up.weight", {H, I}, rand_bf16(H * I, 0.08f));
        add_f32(pfx + "ffn_up.bias", {I}, rand_f32(I, 0.02f));
        add_bf16(pfx + "ffn_down.weight", {I, H}, rand_bf16(I * H, 0.08f));
        add_f32(pfx + "ffn_down.bias", {H}, rand_f32(H, 0.02f));
    }

    const auto gguf_path = tmp.path / "synth_vision_gpu.gguf";
    const auto bmp_path = tmp.path / "synth_vision_gpu.bmp";
    gw.write_to(gguf_path);
    write_test_bmp24(bmp_path, image_size, image_size, rng);

    GlimmerVision vis;
    std::string err;
    CHECK_TRUE(vis.load(gguf_path.string(), err), "vis.load failed: " + err);
    CHECK_TRUE(vision_detail::cuda_vision_available(), "CUDA vision backend must be compiled");

    VisionImageResult r_cpu, r_stream, r_res_cold, r_res_warm, r_stream2, r_cpu2;
    VisionTrace t_cpu, t_stream, t_res_cold, t_res_warm, t_stream2, t_cpu2;
    vis.set_gpu_mode(VisionGpuMode::Off);
    CHECK_TRUE(vis.encode_image_file_traced(bmp_path.string(), r_cpu, &t_cpu, err), "CPU encode failed: " + err);
    vis.set_gpu_mode(VisionGpuMode::Stream2Slot);
    CHECK_TRUE(vis.encode_image_file_traced(bmp_path.string(), r_stream, &t_stream, err), "GPU stream failed: " + err);
    vis.set_gpu_mode(VisionGpuMode::Resident);
    CHECK_TRUE(vis.encode_image_file_traced(bmp_path.string(), r_res_cold, &t_res_cold, err), "GPU resident cold failed: " + err);
    CHECK_TRUE(vis.encode_image_file_traced(bmp_path.string(), r_res_warm, &t_res_warm, err), "GPU resident cached failed: " + err);
    // Switching back to Stream2Slot must release persistent cache cleanly and match 0-ULP.
    vis.set_gpu_mode(VisionGpuMode::Stream2Slot);
    CHECK_TRUE(vis.encode_image_file_traced(bmp_path.string(), r_stream2, &t_stream2, err), "GPU stream2 failed: " + err);
    vis.release_gpu_cache();
    vis.set_gpu_mode(VisionGpuMode::Off);
    CHECK_TRUE(vis.encode_image_file_traced(bmp_path.string(), r_cpu2, &t_cpu2, err), "CPU restore failed: " + err);

    // 2-slot streaming vs resident (cold-upload and cached) must be 0-ULP bit-exact.
    check_zero_ulp_bits(t_stream.layer0_out, t_res_cold.layer0_out, "vision_gpu stream vs res_cold layer0");
    check_zero_ulp_bits(t_stream.mid_out,    t_res_cold.mid_out,    "vision_gpu stream vs res_cold mid");
    check_zero_ulp_bits(t_stream.final_out,  t_res_cold.final_out,  "vision_gpu stream vs res_cold final");
    check_zero_ulp_bits(t_stream.merged_out, t_res_cold.merged_out, "vision_gpu stream vs res_cold merged");
    check_zero_ulp_bits(t_stream.proj_out,   t_res_cold.proj_out,   "vision_gpu stream vs res_cold proj");
    check_zero_ulp_bits(t_res_cold.proj_out, t_res_warm.proj_out,   "vision_gpu res_cold vs res_cached proj");
    check_zero_ulp_bits(t_stream.proj_out,   t_stream2.proj_out,    "vision_gpu stream vs post-res stream proj");
    // Restored CPU path must stay 0-ULP bit-exact vs initial CPU run.
    check_zero_ulp_bits(r_cpu.emb, r_cpu2.emb, "vision CPU restore 0-ULP");

    // GPU BF16 vs CPU reference observable parity across all traced stages.
    check_obs_parity(t_cpu.layer0_out, t_stream.layer0_out, 5e-2, 1e-2, 0.999, "vision_gpu vs CPU layer0");
    check_obs_parity(t_cpu.mid_out,    t_stream.mid_out,    5e-2, 1e-2, 0.999, "vision_gpu vs CPU mid");
    check_obs_parity(t_cpu.final_out,  t_stream.final_out,  5e-2, 1e-2, 0.999, "vision_gpu vs CPU final");
    check_obs_parity(t_cpu.merged_out, t_stream.merged_out, 5e-2, 1e-2, 0.999, "vision_gpu vs CPU merged");
    check_obs_parity(t_cpu.proj_out,   t_stream.proj_out,   5e-2, 1e-2, 0.999, "vision_gpu vs CPU proj");
    std::printf("[PASS] test_vision_gpu_parity (stream==res_cold==res_cached 0-ULP, GPU vs CPU observable parity)\n");
}

} // namespace

int main() {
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
        test_swa_causal_leak_and_wraparound(tmp);
        test_prefix_eviction_and_loader(tmp);
        test_selector_and_topk16_edges();
        test_verify_parity_with_and_without_drafts();
        test_kernel_cpu_reference_parity(tmp, prop);
        test_shared_act_non_aliasing_and_coherency(tmp);
        test_will_consume_q8_1_and_epilogue_parity(tmp, prop);
        test_shift_kv_slot_isolation_with_graph(tmp);
        test_kv_flash_fp32_prefill_parity();
        test_dp4a_t16_parity(prop);
        test_dp4a_pp_parity(prop);
        test_prefill_q8t_async_kernels_parity(prop);
        test_vision_multidim_bounds_check(tmp);
        test_round3_perf_kernels(prop);
        test_vram_diet_and_tiled_prefill(tmp, prop);
        test_batch_split_kv_attention_parity();
        test_batch_multislot_sampling_and_isolation(tmp);
        test_bugsquash_regressions(tmp, prop);
        test_swa_resume_ring_window(tmp);
        test_zero_ulp_determinism_and_graph_parity(tmp);
        test_swa_ring_tight_boundaries(tmp);
        test_q4k_gm_zero_ulp(prop);
        test_kvq_fuse_and_batch_sync_consolidate(tmp);
        test_kvq_tc_split_s1_parity(prop);
        test_vision_gpu_parity(tmp, prop);

        std::printf("[glimmer_unit_tests] ALL TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer_unit_tests] %s\n", e.what());
        return 1;
    }
}
