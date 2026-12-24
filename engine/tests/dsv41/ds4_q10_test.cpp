// engine/tests/dsv41/ds4_q10_test.cpp
// Cleanroom unit test suite for strata-dsv41:
//   1. Q1_0 (qt=41, 18 B / 128 elems) dequant & dot exactness vs FP64 reference
//   2. Q1_0 CPU ISA bit-exact parity: Scalar == AVX2 == AVX-512 (including int8 -128 edge case)
//   3. Cleanroom CPU MoE expert path (iq_cpu_init / iq_cpu_gate_up / iq_cpu_down) with Q1_0
//   4. Direct-GGUF loader (Q1_0 experts, Q5_K dense, DSpark MXFP4 arch=dflash)
//   5. Native 3-format Engram loader: BF16 safetensors (1214), Q8_0 GGUF, IQ4_NL GGUF

#include "ds4_direct_gguf.hpp"
#include "ds4_gguf_cpu.hpp"
#include "ds4_q10_cpu.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

double ref_q10_elem(const uint8_t* blk, int j) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double d = (double) strata::kernels::f32_from_f16(dh);
    const int bit = (blk[2 + (j >> 3)] >> (j & 7)) & 1;
    return bit ? d : -d;
}

double ref_q10_dot_q80(const uint8_t* w, const uint8_t* x, int K) {
    const int nb = K / 128;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wb = w + (size_t) b * 18;
        uint16_t dh;
        std::memcpy(&dh, wb, 2);
        const double dw = (double) strata::kernels::f32_from_f16(dh);
        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t* xb = x + (size_t) (b * 4 + sb) * 34;
            uint16_t xdh;
            std::memcpy(&xdh, xb, 2);
            const double dx = (double) strata::kernels::f32_from_f16(xdh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(xb + 2);
            int64_t isum = 0;
            for (int j = 0; j < 32; ++j) {
                const int idx = sb * 32 + j;
                const int bit = (wb[2 + (idx >> 3)] >> (idx & 7)) & 1;
                isum += bit ? (int64_t) qs[j] : -(int64_t) qs[j];
            }
            acc += dw * dx * (double) isum;
        }
    }
    return acc;
}

void test_q10_dequant_and_dot() {
    using namespace strata::ds4::gguf;
    CHECK(kTypeQ1_0 == 41, "kTypeQ1_0 must be 41");
    CHECK(kQ10BlockElems == 128, "kQ10BlockElems must be 128");
    CHECK(kQ10BlockBytes == 18, "kQ10BlockBytes must be 18");
    CHECK(kQ80BlockBytes == 34, "kQ80BlockBytes must be 34");

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(-2.5f, 2.5f);

    // 1. Dequant exactness on K = 5120
    constexpr int K = 5120;
    std::vector<uint8_t> w((size_t) (K / 128) * 18);
    for (int b = 0; b < K / 128; ++b) {
        const uint16_t dh = strata::kernels::f16_from_f32(scale_dist(rng));
        std::memcpy(w.data() + (size_t) b * 18, &dh, 2);
        for (int i = 0; i < 16; ++i) w[(size_t) b * 18 + 2 + i] = (uint8_t) byte_dist(rng);
    }
    std::vector<float> out_f32(K, 0.0f);
    CHECK(q10_dequant_row(w.data(), out_f32.data(), K), "q10_dequant_row failed");
    double max_err = 0.0;
    for (int i = 0; i < K; ++i) {
        const double ref = ref_q10_elem(w.data() + (size_t) (i / 128) * 18, i & 127);
        max_err = std::max(max_err, std::abs((double) out_f32[(size_t) i] - ref));
    }
    CHECK(max_err == 0.0, "Q1_0 dequant max_err=%g (expected 0)", max_err);

    // 2. Dot product exactness + -128 int8 corner case + ISA parity
    const bool has_avx2 = q10_cpu_tier_ok(Q10CpuTier::Avx2);
    const bool has_avx512 = q10_cpu_tier_ok(Q10CpuTier::Avx512);
    std::printf("  [Q1_0 CPU] active_isa=%s (avx2=%d, avx512=%d)\n",
                q10_cpu_tier_name(q10_cpu_tier()), (int) has_avx2, (int) has_avx512);

    std::vector<uint8_t> x((size_t) (K / 32) * 34);
    for (int sb = 0; sb < K / 32; ++sb) {
        const uint16_t dh = strata::kernels::f16_from_f32(scale_dist(rng));
        std::memcpy(x.data() + (size_t) sb * 34, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(x.data() + (size_t) sb * 34 + 2);
        for (int j = 0; j < 32; ++j) {
            // Deliberately inject -128 into every first lane of every sub-block to verify no int8 negation overflow!
            qs[j] = (j == 0) ? (int8_t) -128 : (int8_t) (byte_dist(rng) - 128);
        }
    }

    double max_rel = 0.0;
    uint32_t avx2_bit_diffs = 0;
    uint32_t avx512_bit_diffs = 0;
    for (int trial = 0; trial < 64; ++trial) {
        // Mutate weight row per trial
        for (int b = 0; b < K / 128; ++b) {
            const uint16_t dh = strata::kernels::f16_from_f32(scale_dist(rng));
            std::memcpy(w.data() + (size_t) b * 18, &dh, 2);
            for (int i = 0; i < 16; ++i) w[(size_t) b * 18 + 2 + i] = (uint8_t) byte_dist(rng);
        }
        const double ref = ref_q10_dot_q80(w.data(), x.data(), K);
        const float s_val = q10_dot_q8_0_scalar(w.data(), x.data(), K);
        const float d_val = q10_dot_q8_0(w.data(), x.data(), K);
        const double rel = std::abs((double) s_val - ref) / (std::abs(ref) + 1e-6);
        max_rel = std::max(max_rel, rel);

        uint32_t s_bits, d_bits;
        std::memcpy(&s_bits, &s_val, 4);
        std::memcpy(&d_bits, &d_val, 4);
        if (has_avx2) {
            const float a2 = q10_dot_q8_0_avx2(w.data(), x.data(), K);
            uint32_t a2_bits;
            std::memcpy(&a2_bits, &a2, 4);
            if (a2_bits != s_bits) ++avx2_bit_diffs;
        }
        if (has_avx512) {
            const float a5 = q10_dot_q8_0_avx512(w.data(), x.data(), K);
            uint32_t a5_bits;
            std::memcpy(&a5_bits, &a5, 4);
            if (a5_bits != s_bits) ++avx512_bit_diffs;
        }
        CHECK(d_bits == s_bits, "dispatched Q1_0 dot differs from scalar on trial %d: %g vs %g", trial, d_val, s_val);
    }
    CHECK(max_rel < 1e-5, "Q1_0 dot max relative error vs FP64=%g (expected < 1e-5)", max_rel);
    CHECK(avx2_bit_diffs == 0, "AVX2 vs Scalar bit diffs = %u (expected 0)", avx2_bit_diffs);
    CHECK(avx512_bit_diffs == 0, "AVX-512 vs Scalar bit diffs = %u (expected 0)", avx512_bit_diffs);
    std::printf("  [Q1_0 CPU] 64 trials K=%d: max_rel=%.3e avx2_diffs=%u avx512_diffs=%u PASS\n",
                K, max_rel, avx2_bit_diffs, avx512_bit_diffs);
}

void test_q10_cpu_moe_lane() {
    using namespace strata::ds4::gguf;
    constexpr int D = 256;
    constexpr int FF = 256;
    constexpr int T = 4;

    IqCpu lay;
    std::string err;
    CHECK(iq_cpu_fmt(41, 41, D, FF, lay, err), "iq_cpu_fmt(Q1_0) failed: %s", err.c_str());
    CHECK(lay.tg == 41 && lay.td == 41, "unexpected layer types");
    CHECK(lay.gu_row == (size_t) (D / 128) * 18, "unexpected gu_row=%zu", lay.gu_row);
    CHECK(lay.d_row == (size_t) (FF / 128) * 18, "unexpected d_row=%zu", lay.d_row);

    std::mt19937 rng(123);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    auto make_q10 = [&](int rows, int cols) {
        std::vector<uint8_t> m((size_t) rows * (size_t) (cols / 128) * 18);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < cols / 128; ++b) {
                uint8_t* p = m.data() + ((size_t) r * (cols / 128) + b) * 18;
                const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.25f);
                std::memcpy(p, &dh, 2);
                for (int i = 0; i < 16; ++i) p[2 + i] = (uint8_t) byte_dist(rng);
            }
        }
        return m;
    };

    const auto w1 = make_q10(FF, D);
    const auto w3 = make_q10(FF, D);
    const auto w2 = make_q10(D, FF);

    std::vector<float> x_f32((size_t) T * D);
    for (float& v : x_f32) v = fdist(rng);

    std::vector<uint8_t> xq((size_t) T * lay.act_bytes);
    const void* xq_ptrs[T];
    for (int t = 0; t < T; ++t) {
        uint8_t* dst = xq.data() + (size_t) t * lay.act_bytes;
        iq_cpu_quant(lay.gu_act, x_f32.data() + (size_t) t * D, D, dst);
        xq_ptrs[t] = dst;
    }

    std::vector<float> hid((size_t) T * FF, 0.0f);
    float* hid_ptrs[T];
    for (int t = 0; t < T; ++t) hid_ptrs[t] = hid.data() + (size_t) t * FF;

    const float swiglu_lim = 10.0f;
    iq_cpu_gate_up(lay, w1.data(), w3.data(), xq_ptrs, T, hid_ptrs, 0, FF, swiglu_lim);

    // Reference gate/up in FP64 using the same quantized Q8_0 activation
    double max_hid_err = 0.0;
    for (int t = 0; t < T; ++t) {
        const uint8_t* xt = xq.data() + (size_t) t * lay.act_bytes;
        for (int r = 0; r < FF; ++r) {
            const double g = ref_q10_dot_q80(w1.data() + (size_t) r * lay.gu_row, xt, D);
            const double u = ref_q10_dot_q80(w3.data() + (size_t) r * lay.gu_row, xt, D);
            const double gg = std::min(g, (double) swiglu_lim);
            const double uu = std::max(-(double) swiglu_lim, std::min((double) swiglu_lim, u));
            const double ref_h = (gg / (1.0 + std::exp(-gg))) * uu;
            max_hid_err = std::max(max_hid_err, std::abs((double) hid[(size_t) t * FF + r] - ref_h));
        }
    }
    CHECK(max_hid_err < 1e-4, "iq_cpu_gate_up(Q1_0) max_err=%g", max_hid_err);

    std::vector<uint8_t> hq((size_t) T * lay.h_bytes);
    const void* hq_ptrs[T];
    for (int t = 0; t < T; ++t) {
        uint8_t* dst = hq.data() + (size_t) t * lay.h_bytes;
        iq_cpu_quant(lay.d_act, hid.data() + (size_t) t * FF, FF, dst);
        hq_ptrs[t] = dst;
    }
    std::vector<float> y((size_t) T * D, 0.0f);
    float* y_ptrs[T];
    for (int t = 0; t < T; ++t) y_ptrs[t] = y.data() + (size_t) t * D;
    iq_cpu_down(lay, w2.data(), hq_ptrs, T, y_ptrs, 0, D);

    double max_y_err = 0.0;
    for (int t = 0; t < T; ++t) {
        const uint8_t* ht = hq.data() + (size_t) t * lay.h_bytes;
        for (int r = 0; r < D; ++r) {
            const double ref_y = ref_q10_dot_q80(w2.data() + (size_t) r * lay.d_row, ht, FF);
            max_y_err = std::max(max_y_err, std::abs((double) y[(size_t) t * D + r] - ref_y));
        }
    }
    CHECK(max_y_err < 1e-4, "iq_cpu_down(Q1_0) max_err=%g", max_y_err);

    // Also verify gg_row_to_bf16 on Q1_0
    std::vector<uint16_t> bf(D, 0);
    CHECK(gg_row_to_bf16(41, w1.data(), D, bf.data()), "gg_row_to_bf16(Q1_0) failed");
    std::printf("  [Q1_0 MoE CPU] gate_up err=%.3e down err=%.3e PASS\n", max_hid_err, max_y_err);
}

// ---- Minimal synthetic GGUF v3 writer for direct loader tests ----
struct GgufWriter {
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> payload;
    };
    struct Ten {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t qtype;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs;
    std::vector<Ten> tens;

    static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t n = b.size();
        b.resize(n + 4);
        std::memcpy(b.data() + n, &v, 4);
    }
    static void append_i32(std::vector<uint8_t>& b, int32_t v) {
        const size_t n = b.size();
        b.resize(n + 4);
        std::memcpy(b.data() + n, &v, 4);
    }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t n = b.size();
        b.resize(n + 8);
        std::memcpy(b.data() + n, &v, 8);
    }
    static void append_f32(std::vector<uint8_t>& b, float v) {
        const size_t n = b.size();
        b.resize(n + 4);
        std::memcpy(b.data() + n, &v, 4);
    }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, (uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        Kv kv{k, 8, {}};
        append_str(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv{k, 4, {}};
        append_u32(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        Kv kv{k, 6, {}};
        append_f32(kv.payload, v);
        kvs.push_back(std::move(kv));
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& arr) {
        Kv kv{k, 9, {}};
        append_u32(kv.payload, 4);
        append_u64(kv.payload, (uint64_t) arr.size());
        for (uint32_t x : arr) append_u32(kv.payload, x);
        kvs.push_back(std::move(kv));
    }
    void add_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t qtype, std::vector<uint8_t> data) {
        tens.push_back({name, std::move(dims), qtype, std::move(data)});
    }

    bool write(const fs::path& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        append_u32(hdr, 3);
        append_u64(hdr, (uint64_t) tens.size());
        append_u64(hdr, (uint64_t) kvs.size());
        for (const auto& kv : kvs) {
            append_str(hdr, kv.key);
            append_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t off = 0;
        for (const auto& t : tens) {
            append_str(hdr, t.name);
            append_u32(hdr, (uint32_t) t.dims.size());
            for (uint64_t d : t.dims) append_u64(hdr, d);
            append_u32(hdr, t.qtype);
            append_u64(hdr, off);
            off = (off + (uint64_t) t.data.size() + 31ull) & ~31ull;
        }
        const size_t data_off = (hdr.size() + 31u) & ~31u;
        hdr.resize(data_off, 0);

        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        for (const auto& t : tens) {
            f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            const size_t pad = ((t.data.size() + 31u) & ~31u) - t.data.size();
            if (pad) {
                uint8_t z[32] = {};
                f.write(reinterpret_cast<const char*>(z), (std::streamsize) pad);
            }
        }
        return (bool) f;
    }
};

bool write_safetensors_bf16(const fs::path& path, const std::string& tname, uint64_t rows, uint64_t cols, uint16_t fill) {
    const uint64_t nbytes = rows * cols * 2;
    const std::string json = "{\"" + tname + "\":{\"dtype\":\"BF16\",\"shape\":[" +
                             std::to_string(rows) + "," + std::to_string(cols) + "],\"data_offsets\":[0," +
                             std::to_string(nbytes) + "]}}";
    const uint64_t hlen = (uint64_t) json.size();
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(json.data(), (std::streamsize) json.size());
    std::vector<uint16_t> buf((size_t) (rows * cols), fill);
    f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) nbytes);
    return (bool) f;
}

void test_direct_gguf_and_3format_engram() {
    using namespace strata::ds4;
    const fs::path tmp = fs::temp_directory_path() / "strata_dsv41_direct_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // 1. Synthetic DeepSeek-V4.1 GGUF with Q1_0 routed experts (qt=41) + Q5_K dense (qt=13) + BF16 embed
    const fs::path model_gguf = tmp / "DeepSeek-V4.1-Flash-1.25.gguf";
    {
        GgufWriter w;
        w.add_str("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", 2);
        w.add_u32("deepseek41.embedding_length", 256);
        w.add_u32("deepseek41.expert_feed_forward_length", 256);
        w.add_u32("deepseek41.expert_count", 2);
        w.add_u32("deepseek41.expert_used_count", 2);
        w.add_u32("deepseek41.attention.head_count", 64);
        w.add_u32("deepseek41.attention.q_lora_rank", 1280);
        w.add_u32("deepseek41.vocab_size", 16);
        w.add_u32("deepseek41.engram.head_count", 2);
        w.add_u32("deepseek41.engram.head_dim", 64);
        w.add_u32("deepseek41.engram.max_ngram_size", 3);
        w.add_u32("deepseek41.engram.pad_token_id", 2);
        w.add_u32("deepseek41.engram.compressed_vocab_size", 16);
        w.add_u32_arr("deepseek41.engram.layer_ids", {1});

        // embed.weight: [256, 16] BF16
        w.add_tensor("token_embd.weight", {256, 16}, 30, std::vector<uint8_t>(16 * 256 * 2, 0x3c));
        // Q5_K dense (qt=13: 176 B / 256 elems)
        w.add_tensor("blk.0.attn_q_a.weight", {256, 256}, 13, std::vector<uint8_t>(256 * 176, 0x11));
        // Same matrix stored with unused higher dims of 1, as GSQ-RCO writes attn_output_b.
        w.add_tensor("blk.0.attn_output_b.weight", {256, 256, 1, 1}, 13, std::vector<uint8_t>(256 * 176, 0x11));
        // Q1_0 3D routed experts (qt=41: 18 B / 128 elems -> 36 B/row * 256 rows = 9216 B/expert * 2 experts)
        const size_t exp_bytes = (size_t) 2 * 256 * (256 / 128) * 18;
        w.add_tensor("blk.0.ffn_gate_exps.weight", {256, 256, 2}, 41, std::vector<uint8_t>(exp_bytes, 0x55));
        w.add_tensor("blk.0.ffn_up_exps.weight", {256, 256, 2}, 41, std::vector<uint8_t>(exp_bytes, 0xaa));
        w.add_tensor("blk.0.ffn_down_exps.weight", {256, 256, 2}, 41, std::vector<uint8_t>(exp_bytes, 0x33));

        // Engram integer lookup tables (1 layer, ngram=3 -> cols=(3-1)*2=4)
        std::vector<int32_t> tok_map(16, 1);
        std::vector<int64_t> mults = {3, 5, 7};
        std::vector<int64_t> primes = {7, 11, 13, 17};
        std::vector<int64_t> offsets = {0, 7, 18, 31};
        auto to_bytes = [](const auto& v) {
            std::vector<uint8_t> b(v.size() * sizeof(v[0]));
            std::memcpy(b.data(), v.data(), b.size());
            return b;
        };
        w.add_tensor("engram_token_map.weight", {16}, 26, to_bytes(tok_map));
        w.add_tensor("engram_multipliers.weight", {3, 1}, 27, to_bytes(mults));
        w.add_tensor("engram_primes.weight", {4, 1}, 27, to_bytes(primes));
        w.add_tensor("engram_offsets.weight", {4, 1}, 27, to_bytes(offsets));
        CHECK(w.write(model_gguf), "failed to write synthetic model GGUF");
    }

    // 2. Synthetic DSpark-3 GGUF (arch=dflash, MXFP4 qt=39 experts + BF16 dense)
    const fs::path dspark_gguf = tmp / "dspark.gguf";
    {
        GgufWriter w;
        w.add_str("general.architecture", "dflash");
        w.add_u32("dflash.block_count", 1);
        w.add_u32("dflash.block_size", 5);
        w.add_u32("dflash.markov_rank", 256);
        w.add_u32("dflash.noise_token_id", 128799);
        w.add_u32("dflash.expert_count", 2);
        w.add_u32("dflash.expert_used_count", 2);
        w.add_u32_arr("dflash.target_layer_ids", {37, 38, 39});

        w.add_tensor("dflash.fc.weight", {256, 256}, 30, std::vector<uint8_t>(256 * 256 * 2, 0));
        // MXFP4 (qt=39): 17 B / 32 elems -> 8 * 17 = 136 B/row * 256 rows = 34816 B/expert * 2
        const size_t mx_exp = (size_t) 2 * 256 * (256 / 32) * 17;
        w.add_tensor("blk.0.ffn_gate_exps.weight", {256, 256, 2}, 39, std::vector<uint8_t>(mx_exp, 0x42));
        w.add_tensor("blk.0.ffn_up_exps.weight", {256, 256, 2}, 39, std::vector<uint8_t>(mx_exp, 0x42));
        w.add_tensor("blk.0.ffn_down_exps.weight", {256, 256, 2}, 39, std::vector<uint8_t>(mx_exp, 0x42));
        CHECK(w.write(dspark_gguf), "failed to write synthetic DSpark GGUF");
    }

    // 3a. Format 1: Official 1214 BF16 Safetensors Engram
    const fs::path eg_st_dir = tmp / "engram_bf16_st";
    fs::create_directories(eg_st_dir, ec);
    const fs::path eg_st_file = eg_st_dir / "model-00047-of-00048.safetensors";
    CHECK(write_safetensors_bf16(eg_st_file, "model.layers.1.engram.engram_embeddings.weight", 64, 64, 0x3f80),
          "failed to write BF16 safetensors Engram");

    {
        DirectLoadRequest req;
        req.model_path = model_gguf.string();
        req.engram_path = eg_st_dir.string();
        req.dspark_path = dspark_gguf.string();
        req.load_dspark = true;
        req.load_vision = false;
        DirectPackData out;
        std::string err;
        CHECK(load_direct_gguf(req, out, err), "load_direct_gguf (BF16 safetensors Engram) failed: %s", err.c_str());

        auto it_wob = out.tensors.find("layers.0.attn.wo_b.weight");
        CHECK(it_wob != out.tensors.end(), "missing layers.0.attn.wo_b.weight");
        if (it_wob != out.tensors.end()) {
            CHECK(it_wob->second.shape.size() == 2 && it_wob->second.shape[0] == 256 && it_wob->second.shape[1] == 256,
                  "wo_b rank-4 [K,N,1,1] was not squeezed to 2D");
        }
        auto it_w1 = out.tensors.find("layers.0.ffn.experts.1.w1.weight");
        CHECK(it_w1 != out.tensors.end(), "missing layers.0.ffn.experts.1.w1.weight");
        if (it_w1 != out.tensors.end()) {
            CHECK(it_w1->second.dtype == "Q1_0", "expert dtype=%s (expected Q1_0)", it_w1->second.dtype.c_str());
            CHECK(it_w1->second.bytes == 256ull * 2 * 18, "expert bytes=%llu", (unsigned long long) it_w1->second.bytes);
        }
        auto it_mtp = out.tensors.find("mtp.0.ffn.experts.0.w1.weight");
        CHECK(it_mtp != out.tensors.end(), "missing mtp.0.ffn.experts.0.w1.weight");
        if (it_mtp != out.tensors.end()) {
            CHECK(it_mtp->second.dtype == "MXFP4", "dspark expert dtype=%s (expected MXFP4)", it_mtp->second.dtype.c_str());
        }
        CHECK(out.kv["dspark_block_size"] == "5", "dspark_block_size=%s", out.kv["dspark_block_size"].c_str());
        CHECK(out.kv["dspark_markov_rank"] == "256", "dspark_markov_rank=%s", out.kv["dspark_markov_rank"].c_str());
        CHECK(out.kv["dspark_noise_token_id"] == "128799", "dspark_noise_token_id=%s", out.kv["dspark_noise_token_id"].c_str());

        auto it_eg = out.tensors.find("layers.1.engram.embed.weight");
        CHECK(it_eg != out.tensors.end(), "missing layers.1.engram.embed.weight (BF16 safetensors)");
        if (it_eg != out.tensors.end()) {
            CHECK(it_eg->second.dtype == "BF16", "engram BF16 dtype=%s", it_eg->second.dtype.c_str());
            CHECK(it_eg->second.bytes == 64ull * 64 * 2, "engram BF16 bytes=%llu", (unsigned long long) it_eg->second.bytes);
            // Verify direct pread at tensor offset reads back exact 0x3f80 BF16 payload!
            std::ifstream ef(out.files[(size_t) it_eg->second.file], std::ios::binary);
            ef.seekg((std::streamoff) it_eg->second.off);
            uint16_t v0 = 0;
            ef.read(reinterpret_cast<char*>(&v0), 2);
            CHECK(v0 == 0x3f80, "BF16 safetensors Engram pread val=0x%04x (expected 0x3f80)", v0);
        }
        CHECK(out.eg_layers == 1 && out.eg_hd == 64 && out.eg_primes.size() == 4, "engram metadata mismatch");
        std::printf("  [Direct-GGUF + BF16 Safetensors Engram + DSpark MXFP4] PASS\n");
    }

    // 3b. Format 2: Q8_0 Engram GGUF (qt=8)
    const fs::path eg_q8_gguf = tmp / "DeepSeek-V4.1-Flash-Engram-Q8_0.gguf";
    {
        GgufWriter w;
        w.add_str("general.architecture", "deepseek41");
        w.add_tensor("blk.1.engram_embed.weight", {64, 64}, 8, std::vector<uint8_t>(64 * (64 / 32) * 34, 0x22));
        CHECK(w.write(eg_q8_gguf), "failed to write Q8_0 Engram GGUF");
    }
    {
        DirectLoadRequest req;
        req.model_path = model_gguf.string();
        req.engram_path = eg_q8_gguf.string();
        req.load_dspark = false;
        req.load_vision = false;
        DirectPackData out;
        std::string err;
        CHECK(load_direct_gguf(req, out, err), "load_direct_gguf (Q8_0 Engram) failed: %s", err.c_str());
        auto it_eg = out.tensors.find("layers.1.engram.embed.weight");
        CHECK(it_eg != out.tensors.end() && it_eg->second.dtype == "Q8_0" && it_eg->second.bytes == 64ull * 68,
              "Q8_0 Engram tensor mismatch");
        std::printf("  [Direct-GGUF + Q8_0 Engram GGUF] PASS\n");
    }

    // 3c. Format 3: RCO single-tensor per_layer_token_embd.weight IQ4_NL Engram GGUF (qt=20)
    // (Total rows = sum of primes = 7+11+13+17 = 48 rows for layer 1)
    const fs::path eg_iq4_gguf = tmp / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf";
    {
        GgufWriter w;
        w.add_str("general.architecture", "deepseek41-engram");
        w.add_tensor("per_layer_token_embd.weight", {64, 48}, 20, std::vector<uint8_t>(48 * (64 / 32) * 18, 0x77));
        CHECK(w.write(eg_iq4_gguf), "failed to write IQ4_NL per_layer_token_embd Engram GGUF");
    }
    {
        DirectLoadRequest req;
        req.model_path = model_gguf.string();
        req.engram_path = eg_iq4_gguf.string();
        req.load_dspark = false;
        req.load_vision = false;
        DirectPackData out;
        std::string err;
        CHECK(load_direct_gguf(req, out, err), "load_direct_gguf (per_layer_token_embd IQ4_NL) failed: %s", err.c_str());
        auto it_eg = out.tensors.find("layers.1.engram.embed.weight");
        CHECK(it_eg != out.tensors.end() && it_eg->second.dtype == "IQ4_NL" && it_eg->second.bytes == 48ull * 36,
              "IQ4_NL per_layer_token_embd tensor mismatch");
        std::printf("  [Direct-GGUF + RCO per_layer_token_embd IQ4_NL GGUF] PASS\n");
    }

    // 3d. Format 4: Official 1214 MXFP8 Safetensors (F8_E4M3 weight + F8_E8M0 scale)
    const fs::path eg_mxfp8_dir = tmp / "engram_mxfp8_st";
    fs::create_directories(eg_mxfp8_dir, ec);
    const fs::path eg_mxfp8_file = eg_mxfp8_dir / "model-00047-of-00048.safetensors";
    {
        const uint64_t rows = 48, cols = 64;
        const uint64_t wb = rows * cols;
        const uint64_t sb = rows * (cols / 32);
        const std::string json =
            "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[48,64],\"data_offsets\":[0," +
            std::to_string(wb) +
            "]},\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[48,2],\"data_offsets\":[" +
            std::to_string(wb) + "," + std::to_string(wb + sb) + "]}}";
        const uint64_t hlen = (uint64_t) json.size();
        std::ofstream f(eg_mxfp8_file, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(json.data(), (std::streamsize) json.size());
        std::vector<uint8_t> wbuf(wb, 0x38);  // FP8 E4M3 1.0
        std::vector<uint8_t> sbuf(sb, 127);   // E8M0 2^(127-127) = 1.0
        f.write(reinterpret_cast<const char*>(wbuf.data()), (std::streamsize) wb);
        f.write(reinterpret_cast<const char*>(sbuf.data()), (std::streamsize) sb);
        CHECK((bool) f, "failed to write MXFP8 safetensors Engram");
    }
    {
        DirectLoadRequest req;
        req.model_path = model_gguf.string();
        req.engram_path = eg_mxfp8_dir.string();
        req.load_dspark = false;
        req.load_vision = false;
        DirectPackData out;
        std::string err;
        CHECK(load_direct_gguf(req, out, err), "load_direct_gguf (1214 MXFP8 safetensors) failed: %s", err.c_str());
        auto it_w = out.tensors.find("layers.1.engram.embed.weight");
        auto it_s = out.tensors.find("layers.1.engram.embed.scale");
        CHECK(it_w != out.tensors.end() && it_w->second.dtype == "FP8" && it_w->second.bytes == 48ull * 64,
              "1214 MXFP8 safetensors weight mismatch");
        CHECK(it_s != out.tensors.end() && it_s->second.dtype == "E8M0" && it_s->second.bytes == 48ull * 2,
              "1214 MXFP8 safetensors scale mismatch");
        std::printf("  [Direct-GGUF + Official 1214 MXFP8 Safetensors (F8_E4M3+F8_E8M0)] PASS\n");
    }

    fs::remove_all(tmp, ec);
}

}  // namespace

int main() {
    std::printf("Running strata-dsv41 cleanroom Q1_0 + Direct-GGUF + 3-format Engram tests...\n");
    test_q10_dequant_and_dot();
    test_q10_cpu_moe_lane();
    test_direct_gguf_and_3format_engram();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL ds4_q10_test CHECKS PASSED!\n");
    return 0;
}
