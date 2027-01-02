// engine/src/glimmer/sycl/glimmer_sycl_tests.dp.cpp
// Cleanroom Intel Arc SYCL + Xe2 ESIMD XMX unit test & AOT register spill audit suite.
// Verifies:
//   1. All 22 quantized GGUF formats: dequant_tile_bf16 vs CPU dequant_row FP64 reference.
//   2. All 22 quantized GGUF formats: launch_gemv_q8_1 vs Q8_1-quantized CPU FP64 reference.
//   3. All 11 hot Xe2 ESIMD XMX formats (8,10,11,12,13,14,18,21,22,23,42) at T=4,8,16,32 vs GEMV.
//   4. Xe2 ESIMD Dense BF16/FP16 GEMM (launch_esimd_fast & launch_esimd_small) vs CPU FP64 reference.
//   5. Exact 2-stage SyclBitplaneHead (Q8_0 & Q6_K) argmax vs exact full GEMV argmax.
//   6. DFlash-2 GPU selector_chain15 vs HostDFlashSelector bit-exact parity.
//   7. Level Zero AOT register spill audit (--spills: zeKernelGetProperties().spillMemSize == 0 B!).

#include "glimmer_cpu_selector.hpp"
#include "glimmer_host_dequant.hpp"
#include "glimmer_model.hpp"
#include "glimmer_sycl_kernels.hpp"
#include "glimmer_sycl_w3.hpp"
#include "glimmer_sycl_sampling.hpp"
#include "glimmer_sycl_tables.hpp"
#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::glimmer;
using namespace strata::glimmer::sycl_kernels;

namespace {

int g_pass = 0;
int g_fail = 0;

void report(const char* name, bool ok, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %-42s %s\n", name, detail.c_str());
    } else {
        ++g_fail;
        std::printf("[FAIL] %-42s %s\n", name, detail.c_str());
    }
}

void fill_random_quant_weights(int qtype, int N, int K, std::vector<uint8_t>& out, uint32_t seed) {
    const size_t rb = row_byte_size(static_cast<uint32_t>(qtype), K);
    out.resize(static_cast<size_t>(N) * rb);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint8_t>(rng() & 0xFFu);

    // Ensure valid finite small fp16 scales at known header positions so dequant_row never produces Inf/NaN.
    auto set_f16 = [&](uint8_t* p, float v) {
        const uint16_t h = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v));
        p[0] = static_cast<uint8_t>(h & 0xFFu);
        p[1] = static_cast<uint8_t>(h >> 8);
    };
    auto rand_scale = [&]() -> float {
        return 0.01f + static_cast<float>(rng() % 50) * 0.002f;
    };

    for (int r = 0; r < N; ++r) {
        uint8_t* row = out.data() + static_cast<size_t>(r) * rb;
        if (qtype == 2 || qtype == 3 || qtype == 6 || qtype == 7 || qtype == 8 || qtype == 20) {
            const size_t bs = (qtype == 2 || qtype == 20) ? 18 : (qtype == 3 ? 20 : (qtype == 6 ? 22 : (qtype == 7 ? 24 : 34)));
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * bs;
                set_f16(blk, rand_scale());
                if (qtype == 3 || qtype == 7) set_f16(blk + 2, rand_scale() * 0.5f);
            }
        } else if (qtype == 42) {
            for (int b = 0; b < K / 64; ++b) set_f16(row + static_cast<size_t>(b) * 18u, rand_scale());
        } else if (qtype == 39) {
            for (int b = 0; b < K / 32; ++b) row[static_cast<size_t>(b) * 17u] = static_cast<uint8_t>(120 + (rng() % 10));
        } else if (qtype == 40) {
            for (int b = 0; b < K / 64; ++b) {
                for (int s = 0; s < 4; ++s) row[static_cast<size_t>(b) * 36u + s] = static_cast<uint8_t>(0x30 + (rng() % 20));
            }
        } else if (qtype == 10) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * 84u;
                set_f16(blk + 80, rand_scale());
                set_f16(blk + 82, rand_scale() * 0.5f);
            }
        } else if (qtype == 11) {
            for (int b = 0; b < K / 256; ++b) set_f16(row + static_cast<size_t>(b) * 110u + 108, rand_scale());
        } else if (qtype == 12 || qtype == 13) {
            const size_t bs = (qtype == 12) ? 144 : 176;
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * bs;
                set_f16(blk, rand_scale());
                set_f16(blk + 2, rand_scale() * 0.5f);
            }
        } else if (qtype == 14) {
            for (int b = 0; b < K / 256; ++b) set_f16(row + static_cast<size_t>(b) * 210u + 208, rand_scale());
        } else if (qtype == 16 || qtype == 17 || qtype == 18 || qtype == 19 || qtype == 21 || qtype == 22 || qtype == 23) {
            const size_t bs = (qtype == 16) ? 66 : (qtype == 17 ? 74 : (qtype == 18 ? 98 : (qtype == 19 ? 50 : (qtype == 21 ? 110 : (qtype == 22 ? 82 : 136)))));
            for (int b = 0; b < K / 256; ++b) set_f16(row + static_cast<size_t>(b) * bs, rand_scale());
        } else if (qtype == 29) {
            // Ensure d_bits in scales[0..3] upper nibbles forms a normal fp16 (0x2C00 = 0.0625)
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * 56u;
                uint16_t s0 = static_cast<uint16_t>((rng() & 0x0FFFu) | 0x0000u);
                uint16_t s1 = static_cast<uint16_t>((rng() & 0x0FFFu) | 0x0000u);
                uint16_t s2 = static_cast<uint16_t>((rng() & 0x0FFFu) | 0xC000u);
                uint16_t s3 = static_cast<uint16_t>((rng() & 0x0FFFu) | 0x2000u);
                std::memcpy(blk + 48, &s0, 2);
                std::memcpy(blk + 50, &s1, 2);
                std::memcpy(blk + 52, &s2, 2);
                std::memcpy(blk + 54, &s3, 2);
            }
        }
    }
}

// Verify the same inputs as a window and one row at a time. Check FP32
// outputs too, since a rounded residual is reused by the following layer.
void test_verify_activations(sycl::queue& q) {
    constexpr int max_rows = 64, H = 6656, F = 19968, capacity = max_rows * F;
    constexpr float eps = 1e-5f;
    std::mt19937 rng(19669);
    std::vector<float> input(capacity), other(capacity);
    for (auto* data : {&input, &other}) {
        for (auto& v : *data) v = (static_cast<int>(rng() % 20001) - 10000) * 0.00021f;
    }
    // Near a Q8_1 half step. Using the reciprocal to form the scale can
    // change one code even when inputs and the stored half scale agree.
    input[0] = 4.5f;
    input[1] = 0.19488189f;
    other[0] = other[1] = 0.0f;
    auto* x = sycl::aligned_alloc_device<float>(256, capacity, q);
    auto* b = sycl::aligned_alloc_device<float>(256, capacity, q);
    auto* y = sycl::aligned_alloc_device<float>(256, capacity, q);
    auto* q8 = sycl::aligned_alloc_device<Q81BlockRaw>(256, capacity / 32, q);
    if (!x || !b || !y || !q8) throw std::bad_alloc();
    q.memcpy(b, other.data(), capacity * sizeof(float)).wait_and_throw();

    auto check = [&](const char* name, int width, bool residual, bool norm, bool quant, auto launch) {
        auto run = [&](int rows, bool verify) {
            const int n = rows * width;
            q.memcpy(x, input.data(), n * sizeof(float));
            if (norm) q.memset(y, verify ? 0x55 : 0xaa, n * sizeof(float));
            if (quant) q.memset(q8, verify ? 0x55 : 0xaa, (n / 32) * sizeof(Q81BlockRaw));
            const int batch = verify ? rows : 1;
            for (int off = 0; off < n; off += batch * width) {
                launch(x + off, b + off, y + off, q8 + off / 32, batch, VerifyWindow{verify ? rows : 0});
            }
            std::vector<uint8_t> out;
            auto append = [&](const void* src, size_t bytes) {
                const size_t offset = out.size();
                out.resize(offset + bytes);
                q.memcpy(out.data() + offset, src, bytes).wait_and_throw();
            };
            if (residual) append(x, n * sizeof(float));
            if (norm) append(y, n * sizeof(float));
            if (quant) append(q8, (n / 32) * sizeof(Q81BlockRaw));
            return out;
        };
        int first_diff = 0;
        for (int t : {2, 3, 4, 5, 7, 8, 9, 16, 32, 64}) {
            const auto single = run(t, false);
            if (run(t, true) != single && !first_diff) first_diff = t;
        }
        report(name, !first_diff, first_diff ? "first mismatch at T=" + std::to_string(first_diff) : "");
    };

    for (bool quant : {false, true}) {
        check(quant ? "verify_rms_q8" : "verify_rms", H, false, true, quant,
              [&](float* a, float*, float* out, Q81BlockRaw* dst, int t, VerifyWindow v) {
                  if (quant) launch_rmsnorm_q8_1(q, a, b, out, dst, t, H, eps, v);
                  else launch_rmsnorm(q, a, b, out, t, H, eps, v);
              });
        check(quant ? "verify_residual_q8" : "verify_residual", H, true, true, quant,
              [&](float* a, float* br, float* out, Q81BlockRaw* dst, int t, VerifyWindow v) {
                  if (quant) launch_residual_rmsnorm_q8_1(q, a, br, b, b + H, out, dst, t, H, eps, eps, v);
                  else launch_residual_rmsnorm(q, a, br, b, b + H, out, t, H, eps, eps, v);
              });
    }
    check("verify_quant", H, false, false, true,
          [&](float* a, float*, float*, Q81BlockRaw* dst, int t, VerifyWindow v) {
              launch_quantize_q8_1(q, a, dst, t * H, v);
          });
    check("verify_attn_gate", 4096, false, false, true,
          [&](float* a, float* gate, float*, Q81BlockRaw* dst, int t, VerifyWindow v) {
              launch_attn_gate_quant_q8_1(q, a, gate, dst, t * 4096, v);
          });
    for (int width : {8192, F}) {
        check(width == F ? "verify_swiglu" : "verify_swiglu_slice", width, false, false, true,
              [&](float* a, float* up, float*, Q81BlockRaw* dst, int t, VerifyWindow v) {
                  launch_swiglu_quant_q8_1(q, a, up, dst, t * width, false, v);
              });
    }
    for (auto* p : {x, b, y}) sycl::free(p, q);
    sycl::free(q8, q);
}

void test_kv5_causal(sycl::queue& q) {
    if (!w2_kv5_active()) {
        std::printf("[SKIP] Wave-2 Q5_0 attention is disabled\n");
        return;
    }
    constexpr int H = 32, HKV = 2, D = 128, max_rows = 64, cap = 32768 + max_rows;
    constexpr int q_stride = H * D, kv_stride = HKV * D;
    const size_t bytes = w2_kv5_cache_bytes(HKV, D, cap);
    auto* kc = sycl::aligned_alloc_device<uint8_t>(256, bytes, q);
    auto* vc = sycl::aligned_alloc_device<uint8_t>(256, bytes, q);
    auto alloc = [&](size_t n) { return sycl::aligned_alloc_device<float>(256, n, q); };
    constexpr int prefill = 65; // First chunk beyond the verification range.
    auto* queries = alloc(2 * prefill * q_stride);
    auto* keys = alloc(cap * kv_stride);
    auto* values = alloc(cap * kv_stride);
    auto* output = alloc(2 * prefill * q_stride);
    if (!kc || !vc || !queries || !keys || !values || !output) throw std::bad_alloc();
    std::mt19937 rng(10236);
    std::vector<float> tmp(cap * kv_stride);
    auto upload = [&](float* ptr, int n, bool vary) {
        // Give three of token 160's four V blocks a smaller relative scale.
        for (int i = 0; i < n; ++i) {
            tmp[i] = (static_cast<int>(rng() % 20001) - 10000) * 0.00017f;
            if (vary && i / kv_stride == 160 && (i % D) >= 32) tmp[i] *= 0.1738f;
        }
        q.memcpy(ptr, tmp.data(), n * sizeof(float)).wait_and_throw();
    };
    upload(queries, max_rows * q_stride, false);
    upload(keys, cap * kv_stride, false);
    upload(values, cap * kv_stride, true);
    q.memset(kc, 0, bytes);
    q.memset(vc, 0, bytes);
    auto append = [&](int pos, int n) {
        launch_w2_kv5_append(q, keys + pos * kv_stride, values + pos * kv_stride, false,
                             kc, vc, n, HKV, D, cap, pos);
    };
    auto attn = [&](int pos, int n, bool single) {
        const int step = single ? 1 : n;
        q.memset(output, single ? 0x55 : 0xaa, n * q_stride * sizeof(float));
        for (int i = 0; i < n; i += step) {
            if (!launch_w2_kv5_solo_attention(q, queries + i * q_stride, kc, vc, output + i * q_stride,
                                               pos + i, step, H, HKV, D, 0, cap, 1.0f / std::sqrt(float(D))))
                throw std::runtime_error("Q5_0 attention did not dispatch");
            if (single) q.wait_and_throw();
        }
        std::vector<float> result(n * q_stride);
        q.memcpy(result.data(), output, result.size() * sizeof(float)).wait_and_throw();
        return result;
    };
    auto diff = [](const std::vector<float>& a, const std::vector<float>& b, const std::string& name) {
        int count = 0, rows = 0;
        for (size_t i = 0; i < a.size(); i += q_stride) {
            if (std::memcmp(a.data() + i, b.data() + i, q_stride * sizeof(float))) ++rows;
            for (size_t j = i; j < i + q_stride; ++j) {
                if (!std::isfinite(a[j]) || !std::isfinite(b[j])) throw std::runtime_error("nonfinite");
                if (std::memcmp(&a[j], &b[j], sizeof(float))) ++count;
            }
        }
        report(name.c_str(), count == 0, "rows=" + std::to_string(rows) + " values=" + std::to_string(count));
    };
    // Append 15 masked tokens to the same physical tile. The query and
    // every visible KV cell stay identical.
    append(0, 161);
    const auto prior = attn(160, 1, false);
    append(161, 15);
    const auto after = attn(160, 1, false);
    diff(prior, after, "kv5_future_values");
    diff(after, attn(160, 1, true), "kv5_repeat");
    // Compare each complete window to single-token calls on the same
    // cache, including windows that straddle a change in split count.
    append(176, cap - 176);
    for (int t : {5, 16, 32, 64}) {
        for (int pos : {160, 1000, 1023, 2047, 4095, 8191, 16380, 32767}) {
            const auto single = attn(pos, t, true);
            diff(single, attn(pos, t, false), "kv5_t" + std::to_string(t) + "_pos" + std::to_string(pos));
        }
    }
    // Duplicate every group of 16 queries to exercise the generic GQA-32
    // kernel on identical inputs. At position 4096 the split count for
    // a single query is eight in both paths. Prefill uses one split.
    constexpr int group = 16 * D;
    std::vector<float> input(prefill * q_stride), twice(2 * input.size());
    for (auto& x : input) x = (static_cast<int>(rng() % 20001) - 10000) * 0.00017f;
    for (size_t i = 0; i < input.size(); i += group) {
        std::copy_n(input.data() + i, group, twice.data() + 2 * i);
        std::copy_n(input.data() + i, group, twice.data() + 2 * i + group);
    }
    auto run = [&](int rows, int heads, const std::vector<float>& x) {
        std::vector<float> y(rows * heads * D);
        q.memcpy(queries, x.data(), y.size() * sizeof(float));
        q.memset(output, heads == H ? 0x55 : 0xaa, y.size() * sizeof(float));
        if (!launch_w2_kv5_solo_attention(q, queries, kc, vc, output, 4096, rows, heads, HKV, D,
                                           0, cap, 1.0f / std::sqrt(float(D))))
            throw std::runtime_error("Q5_0 attention did not dispatch");
        q.memcpy(y.data(), output, y.size() * sizeof(float)).wait_and_throw();
        return y;
    };
    for (int rows : {1, prefill}) {
        const auto result = run(rows, H, input);
        const auto ref = run(rows, 2 * H, twice);
        bool ok = true;
        for (size_t i = 0; i < result.size(); i += group)
            for (int copy = 0; copy < 2; ++copy)
                ok &= std::memcmp(result.data() + i, ref.data() + 2 * i + copy * group, group * sizeof(float)) == 0;
        report(rows == 1 ? "kv5_gqa16_split" : "kv5_gqa16_prefill", ok);
    }
    for (auto* p : {queries, keys, values, output}) sycl::free(p, q);
    sycl::free(kc, q);
    sycl::free(vc, q);
}


void test_all_quant_formats(sycl::queue& q, const sycl_rt::SyclIqTables& tbl) {
    const int qtypes[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 42};
    const int K = 512; // even # of 256-superblocks -> tests both even & odd blocks!
    const int N = 48;
    const int T = 64;  // tests T=64 1-pass, T=32, T=16, and T=1 bit-exact parity!

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_x(static_cast<size_t>(T) * K);
    for (float& v : h_x) v = dist(rng);

    float* d_x = sycl::aligned_alloc_device<float>(256, h_x.size(), q);
    Q81BlockRaw* d_q8 = sycl::aligned_alloc_device<Q81BlockRaw>(256, static_cast<size_t>(T) * (K / 32), q);
    Q81Tile16* d_q8_tiles = sycl::aligned_alloc_device<Q81Tile16>(256, 4u * static_cast<size_t>(K / 32), q);
    Q81Tile16Split* d_q8_split = sycl::aligned_alloc_device<Q81Tile16Split>(256, 4u * static_cast<size_t>(K / 32), q);
    uint16_t* d_deq = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(N) * K, q);
    uint8_t* d_scratch = sycl::aligned_alloc_device<uint8_t>(256, 4u * 1024u * 1024u, q);
    float* d_y_gemv = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(T) * N, q);
    float* d_y_xmx = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(T) * N, q);
    float* d_y_xmx1 = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(N), q);

    q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();
    launch_quantize_q8_1(q, d_x, d_q8, T * K);
    launch_pack_q8_1_tiles(q, d_q8, d_q8_tiles, d_q8_split, T, K / 32);
    q.wait();

    // Read back quantized x_q8_1 so we compute exact Q8_1 reference dot product
    std::vector<Q81BlockRaw> h_q8(static_cast<size_t>(T) * (K / 32));
    q.memcpy(h_q8.data(), d_q8, h_q8.size() * sizeof(Q81BlockRaw)).wait();
    std::vector<float> h_x_q(static_cast<size_t>(T) * K);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < K / 32; ++b) {
            const auto& blk = h_q8[static_cast<size_t>(t) * (K / 32) + b];
            const float dx = fp16_bits_to_f32(blk.d_bits);
            for (int j = 0; j < 32; ++j) {
                h_x_q[static_cast<size_t>(t) * K + b * 32 + j] = dx * static_cast<float>(blk.qs[j]);
            }
        }
    }

    for (int qt : qtypes) {
        std::vector<uint8_t> h_w;
        fill_random_quant_weights(qt, N, K, h_w, 1000u + static_cast<uint32_t>(qt));
        const size_t rb = row_byte_size(static_cast<uint32_t>(qt), K);

        // CPU FP64 dequant reference
        std::vector<float> w_ref(static_cast<size_t>(N) * K, 0.0f);
        for (int r = 0; r < N; ++r) {
            dequant_row(qt, h_w.data() + static_cast<size_t>(r) * rb, w_ref.data() + static_cast<size_t>(r) * K, K);
        }

        uint8_t* d_w = sycl::aligned_alloc_device<uint8_t>(256, h_w.size(), q);
        q.memcpy(d_w, h_w.data(), h_w.size()).wait();

        // 1. Dequant BF16 check
        bool ok_deq = launch_dequant_tile_bf16(q, qt, d_w, d_deq, 0, N, K, tbl);
        q.wait();
        std::vector<uint16_t> h_deq(static_cast<size_t>(N) * K);
        q.memcpy(h_deq.data(), d_deq, h_deq.size() * sizeof(uint16_t)).wait();
        float max_deq_err = 0.0f;
        for (size_t i = 0; i < w_ref.size(); ++i) {
            const float ref_bf = bf16_bits_to_f32(f32_to_bf16_rne(w_ref[i]));
            const float got_bf = bf16_bits_to_f32(h_deq[i]);
            max_deq_err = std::max(max_deq_err, std::fabs(ref_bf - got_bf));
        }

        // 2. GEMV Q8_1 check
        bool ok_gemv = launch_gemv_q8_1(q, qt, d_w, d_q8, d_y_gemv, K, N, T, tbl);
        q.wait();
        std::vector<float> h_yg(static_cast<size_t>(T) * N);
        q.memcpy(h_yg.data(), d_y_gemv, h_yg.size() * sizeof(float)).wait();
        float max_gemv_rel = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N; ++r) {
                double ref = 0.0;
                double l1 = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double wv = static_cast<double>(w_ref[static_cast<size_t>(r) * K + k]);
                    const double xv = static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
                    ref += wv * xv;
                    l1 += std::fabs(wv * xv);
                }
                const float err = static_cast<float>(std::fabs(ref - h_yg[static_cast<size_t>(t) * N + r]));
                const float rel = err / static_cast<float>(std::max(1.0, l1));
                max_gemv_rel = std::max(max_gemv_rel, rel);
            }
        }

        // 3. Fast-IQ lossless repack check (if IQ* source) + SOA-16 In-Place Repack + Dequant + ESIMD XMX INT8 DPAS check (T=64 & T=1==T=64!)
        bool ran_xmx = false;
        float max_xmx_err = 0.0f;
        float max_soa_deq_err = 0.0f;
        bool t1_exact = true;
        bool fast_iq_ok = true;
        float fast_iq_deq_err = 0.0f;
        float fast_iq_xmx_diff = 0.0f;
        const int fast_qt = fast_iq_target_qtype(qt);
        std::vector<float> h_yx_fast;
        if (fast_qt != 0) {
            const size_t fbytes = fast_iq_bytes(fast_qt, K, N);
            uint8_t* d_fast = sycl::aligned_alloc_device<uint8_t>(256, fbytes, q);
            bool ok_frp = launch_repack_iq_to_fast_soa16(q, qt, d_w, d_fast, K, N, tbl);
            bool ok_fdeq = ok_frp && launch_dequant_tile_bf16_soa16(q, fast_qt, d_fast, d_deq, 0, N, K, tbl);
            q.wait();
            if (ok_fdeq) {
                std::vector<uint16_t> h_fdeq(static_cast<size_t>(N) * K);
                q.memcpy(h_fdeq.data(), d_deq, h_fdeq.size() * sizeof(uint16_t)).wait();
                for (size_t i = 0; i < h_fdeq.size(); ++i) {
                    fast_iq_deq_err = std::max(fast_iq_deq_err,
                                               std::fabs(bf16_bits_to_f32(h_deq[i]) - bf16_bits_to_f32(h_fdeq[i])));
                }
            } else {
                fast_iq_ok = false;
            }
            bool ok_fxmx = ok_frp && launch_esimd_xmx_q8_1_soa16(q, fast_qt, d_fast, d_q8, d_q8_tiles, d_q8_split, d_y_xmx, K, N, T, tbl);
            bool ok_fxmx1 = ok_fxmx && launch_esimd_xmx_q8_1_soa16(q, fast_qt, d_fast, d_q8, d_q8_tiles, d_q8_split, d_y_xmx1, K, N, 1, tbl);
            q.wait();
            if (ok_fxmx1) {
                h_yx_fast.resize(static_cast<size_t>(T) * N);
                std::vector<float> h_yx_fast1(static_cast<size_t>(N));
                q.memcpy(h_yx_fast.data(), d_y_xmx, h_yx_fast.size() * sizeof(float));
                q.memcpy(h_yx_fast1.data(), d_y_xmx1, h_yx_fast1.size() * sizeof(float)).wait();
                for (int r = 0; r < N; ++r) {
                    if (h_yx_fast[r] != h_yx_fast1[r]) fast_iq_ok = false;
                }
            } else {
                fast_iq_ok = false;
            }
            sycl::free(d_fast, q);
        }

        if (is_soa16_qtype(qt)) {
            bool ok_rp = launch_repack_soa16(q, qt, d_w, d_scratch, 4u * 1024u * 1024u, K, N);
            bool ok_sdeq = ok_rp && launch_dequant_tile_bf16_soa16(q, qt, d_w, d_deq, 0, N, K, tbl);
            q.wait();
            if (ok_sdeq) {
                std::vector<uint16_t> h_sdeq(static_cast<size_t>(N) * K);
                q.memcpy(h_sdeq.data(), d_deq, h_sdeq.size() * sizeof(uint16_t)).wait();
                for (size_t i = 0; i < h_sdeq.size(); ++i) {
                    max_soa_deq_err = std::max(max_soa_deq_err,
                                               std::fabs(bf16_bits_to_f32(h_deq[i]) - bf16_bits_to_f32(h_sdeq[i])));
                }
            } else {
                max_soa_deq_err = 999.0f;
            }
            ran_xmx = ok_rp && launch_esimd_xmx_q8_1_soa16(q, qt, d_w, d_q8, d_q8_tiles, d_q8_split, d_y_xmx, K, N, T, tbl);
            if (ran_xmx) {
                bool ran_t1 = launch_esimd_xmx_q8_1_soa16(q, qt, d_w, d_q8, d_q8_tiles, d_q8_split, d_y_xmx1, K, N, 1, tbl);
                q.wait();
                std::vector<float> h_yx(static_cast<size_t>(T) * N);
                std::vector<float> h_yx1(static_cast<size_t>(N));
                q.memcpy(h_yx.data(), d_y_xmx, h_yx.size() * sizeof(float));
                q.memcpy(h_yx1.data(), d_y_xmx1, h_yx1.size() * sizeof(float)).wait();
                for (size_t i = 0; i < h_yx.size(); ++i) {
                    max_xmx_err = std::max(max_xmx_err, std::fabs(h_yg[i] - h_yx[i]));
                    if (!h_yx_fast.empty()) {
                        fast_iq_xmx_diff = std::max(fast_iq_xmx_diff, std::fabs(h_yx[i] - h_yx_fast[i]));
                    }
                }
                if (!ran_t1) t1_exact = false;
                for (int r = 0; r < N; ++r) {
                    if (h_yx[r] != h_yx1[r]) t1_exact = false;
                }
            }
        }

        sycl::free(d_w, q);

        char name[64], detail[240];
        std::snprintf(name, sizeof(name), "quant_type_%02d", qt);
        if (fast_qt != 0) {
            std::snprintf(detail, sizeof(detail), "deq=%.1e sdeq=%.1e fdeq=%.1e fdiff=%.1e gemv=%.2e xmx=%s(%.2e,t1eq=%d)",
                          max_deq_err, max_soa_deq_err, fast_iq_deq_err, fast_iq_xmx_diff,
                          max_gemv_rel, ran_xmx ? "ON" : "skip", max_xmx_err, t1_exact ? 1 : 0);
        } else {
            std::snprintf(detail, sizeof(detail), "deq=%.1e sdeq=%.1e gemv=%.2e xmx=%s(%.2e,t1eq=%d)",
                          max_deq_err, max_soa_deq_err, max_gemv_rel, ran_xmx ? "ON" : "skip", max_xmx_err, t1_exact ? 1 : 0);
        }
        const bool pass = ok_deq && ok_gemv && (max_deq_err < 1e-2f) && (max_soa_deq_err == 0.0f) &&
                          (max_gemv_rel < 5e-3f) && (!ran_xmx || (max_xmx_err < 2e-3f && t1_exact)) &&
                          (fast_qt == 0 || (fast_iq_ok && fast_iq_deq_err == 0.0f && fast_iq_xmx_diff < 1e-3f));
        report(name, pass, detail);
    }

    sycl::free(d_x, q);
    sycl::free(d_q8, q);
    sycl::free(d_q8_tiles, q);
    sycl::free(d_q8_split, q);
    sycl::free(d_deq, q);
    sycl::free(d_scratch, q);
    sycl::free(d_y_gemv, q);
    sycl::free(d_y_xmx, q);
    sycl::free(d_y_xmx1, q);
}

// The standalone quantizer can switch to Wave-2 at three 6656-wide rows,
// before RMSNorm does. Compare with SG32 quantization one row at a time.
void test_sg32_norm_q8(sycl::queue& q) {
    const char* off = std::getenv("STRATA_GLIMMER_NO_W2_NORM");
    const bool w2 = sycl_rt::device_info(0).is_xe2_plus && (!off || off[0] == '0');
    constexpr int H = 6656;
    const int cap = (w2 ? 64 : 1024) * H;
    constexpr float eps = 1e-5f;
    std::mt19937 rng(6656);
    std::vector<float> input(cap), branch(cap), weight(H);
    for (auto* data : {&input, &branch, &weight}) {
        for (float& v : *data) v = (static_cast<int>(rng() % 20001) - 10000) * 0.0001f;
    }
    // Straddle 5.5 quantization steps relative to a 4.5 block maximum.
    for (int i = 0; i < cap; i += H) {
        input[i] = 4.5f;
        input[i + 1] = 0.19488189f;
        input[i + 2] = -std::nextafter(input[i + 1], 1.0f);
        branch[i] = branch[i + 1] = branch[i + 2] = 0.0f;
    }
    weight[0] = weight[1] = weight[2] = 1.0f;

    auto* x = sycl::aligned_alloc_device<float>(256, cap, q);
    auto* b = sycl::aligned_alloc_device<float>(256, cap, q);
    auto* w = sycl::aligned_alloc_device<float>(256, H, q);
    auto* y = sycl::aligned_alloc_device<float>(256, cap, q);
    auto* dst = sycl::aligned_alloc_device<Q81BlockRaw>(256, cap / 32, q);
    if (!x || !b || !w || !y || !dst) throw std::bad_alloc();
    q.memcpy(w, weight.data(), H * sizeof(float));
    q.memcpy(b, branch.data(), cap * sizeof(float));
    auto run = [&](bool residual, int rows, bool reference) {
        const size_t fp = rows * H * sizeof(float);
        const size_t packed = rows * H / 32 * sizeof(Q81BlockRaw);
        q.memcpy(x, input.data(), fp);
        q.memset(y, reference ? 0xaa : 0x55, fp);
        q.memset(dst, reference ? 0xaa : 0x55, packed);
        if (reference) {
            for (int off = 0; off < rows * H; off += H) {
                if (residual) launch_residual_rmsnorm(q, x + off, b + off, w, w, y + off, 1, H, eps, eps);
                else launch_rmsnorm(q, x + off, w, y + off, 1, H, eps);
                launch_quantize_q8_1(q, y + off, dst + off / 32, H);
            }
        } else if (residual) {
            launch_residual_rmsnorm_q8_1(q, x, b, w, w, y, dst, rows, H, eps, eps);
        } else {
            launch_rmsnorm_q8_1(q, x, w, y, dst, rows, H, eps);
        }
        std::vector<uint8_t> bytes(2 * fp + packed);
        q.memcpy(bytes.data(), x, fp);
        q.memcpy(bytes.data() + fp, y, fp);
        q.memcpy(bytes.data() + 2 * fp, dst, packed).wait_and_throw();
        return bytes;
    };
    // Cover both sides of each split/fused boundary and a full prefill chunk.
    for (int rows : {1, 5, 8, 9, 16, 32, 64, 109, 110, 120, 121, 128, 256, 512, 1024}) {
        if (w2 && rows >= 8) continue; // Run with STRATA_GLIMMER_NO_W2_NORM=1 for these shapes.
        for (bool residual : {false, true}) {
            auto expected = run(residual, rows, true);
            report(residual ? "sg32_residual_q8" : "sg32_rms_q8",
                   run(residual, rows, false) == expected, "rows=" + std::to_string(rows));
        }
    }
    for (float* p : {x, b, w, y}) sycl::free(p, q);
    sycl::free(dst, q);
}

void test_dense_xmx_gemm(sycl::queue& q) {
    const int T = 128, N = 256, K = 512;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> h_w(static_cast<size_t>(N) * K), h_x(static_cast<size_t>(T) * K);
    for (auto& v : h_w) v = f32_to_bf16_rne(dist(rng));
    for (auto& v : h_x) v = f32_to_bf16_rne(dist(rng));

    uint16_t* d_w = sycl::aligned_alloc_device<uint16_t>(256, h_w.size(), q);
    uint16_t* d_x = sycl::aligned_alloc_device<uint16_t>(256, h_x.size(), q);
    float* d_y = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(T) * N, q);
    q.memcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t));
    q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t)).wait();

    launch_xmx_dense_gemm_bf16(q, d_w, K, d_x, K, d_y, N, N, T, K, 1.0f, 0.0f);
    q.wait();
    std::vector<float> h_y(static_cast<size_t>(T) * N);
    q.memcpy(h_y.data(), d_y, h_y.size() * sizeof(float)).wait();

    float max_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += static_cast<double>(bf16_bits_to_f32(h_w[static_cast<size_t>(n) * K + k])) *
                       static_cast<double>(bf16_bits_to_f32(h_x[static_cast<size_t>(t) * K + k]));
            }
            max_err = std::max(max_err, static_cast<float>(std::fabs(ref - h_y[static_cast<size_t>(t) * N + n])));
        }
    }
    sycl::free(d_w, q);
    sycl::free(d_x, q);
    sycl::free(d_y, q);

    // Quick BF16 XMX throughput check (512 x 4096 x 4096): row-major vs zero-transpose VNNI!
    const int BT = 512, BN = 4096, BK = 4096;
    uint16_t* bw = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(BN) * BK, q);
    uint16_t* bx = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(BT) * BK, q);
    float* by = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(BT) * BN, q);
    q.memset(bw, 0, static_cast<size_t>(BN) * BK * sizeof(uint16_t));
    q.memset(bx, 0, static_cast<size_t>(BT) * BK * sizeof(uint16_t)).wait();
    launch_xmx_dense_gemm_bf16(q, bw, BK, bx, BK, by, BN, BN, BT, BK, 1.0f, 0.0f);
    q.wait();
    const auto tb0 = std::chrono::steady_clock::now();
    constexpr int kIters = 10;
    for (int it = 0; it < kIters; ++it) {
        launch_xmx_dense_gemm_bf16(q, bw, BK, bx, BK, by, BN, BN, BT, BK, 1.0f, 0.0f);
    }
    q.wait();
    const double sec_rm = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    const double tflops_rm = (2.0 * BT * BN * BK * kIters) / (sec_rm * 1e12);

    launch_xmx_dense_gemm_bf16_vnni(q, bw, bx, BK, by, BN, BN, BT, BK, 1.0f, 0.0f);
    q.wait();
    const auto tb1 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        launch_xmx_dense_gemm_bf16_vnni(q, bw, bx, BK, by, BN, BN, BT, BK, 1.0f, 0.0f);
    }
    q.wait();
    const double sec_vn = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb1).count();
    const double tflops_vn = (2.0 * BT * BN * BK * kIters) / (sec_vn * 1e12);

    // Also verify VNNI numerical accuracy on 128 x 256 x 512!
    std::vector<uint32_t> h_vnni(static_cast<size_t>(N / 16) * (K / 16) * 128u, 0u);
    for (int nt = 0; nt < N / 16; ++nt) {
        for (int kb = 0; kb < K / 16; ++kb) {
            for (int p = 0; p < 8; ++p) {
                for (int r = 0; r < 16; ++r) {
                    const uint16_t lo = h_w[static_cast<size_t>(nt * 16 + r) * K + kb * 16 + 2 * p];
                    const uint16_t hi = h_w[static_cast<size_t>(nt * 16 + r) * K + kb * 16 + 2 * p + 1];
                    h_vnni[(static_cast<size_t>(nt) * (K / 16) + kb) * 128u + p * 16 + r] =
                        static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
        }
    }
    q.memcpy(bw, h_vnni.data(), h_vnni.size() * sizeof(uint32_t));
    q.memcpy(bx, h_x.data(), h_x.size() * sizeof(uint16_t)).wait();
    launch_xmx_dense_gemm_bf16_vnni(q, bw, bx, K, by, N, N, T, K, 1.0f, 0.0f);
    q.wait();
    std::vector<float> h_yv(static_cast<size_t>(T) * N);
    q.memcpy(h_yv.data(), by, h_yv.size() * sizeof(float)).wait();
    if (sycl_rt::device_info(0).is_bmg) {
        // Exercise a partially filled activation tile and its 2D prefetch bounds.
        const int rows = T - 5;
        std::vector<float> warm(static_cast<size_t>(rows) * N);
        q.memset(by, 0xff, warm.size() * sizeof(float));
        launch_xmx_dense_gemm_bf16_vnni(q, bw, bx, K, by, N, N, rows, K, 1.0f, 0.0f, true);
        q.memcpy(warm.data(), by, warm.size() * sizeof(float)).wait_and_throw();
        report("vnni_prefetch_partial_exact", std::memcmp(warm.data(), h_yv.data(), warm.size() * sizeof(float)) == 0);
    }
    float max_err_v = 0.0f;
    for (size_t i = 0; i < h_y.size(); ++i) {
        max_err_v = std::max(max_err_v, std::fabs(h_y[i] - h_yv[i]));
    }
    sycl::free(bw, q);
    sycl::free(bx, q);
    sycl::free(by, q);

    char det[128];
    std::snprintf(det, sizeof(det), "max_err=%.2e vnni_diff=%.2e rm=%.1fT vnni=%.1fT", max_err, max_err_v, tflops_rm, tflops_vn);
    report("esimd_dense_gemm_bf16_128x256x512", max_err < 1e-3f && max_err_v < 1e-4f, det);
}

void test_bitplane_head(sycl::queue& q, const sycl_rt::SyclIqTables& tbl) {
    const int K = 512, N = 2048, T = 16;
    for (int qt : {8, 14}) {
        std::vector<uint8_t> h_w;
        fill_random_quant_weights(qt, N, K, h_w, 9000u + static_cast<uint32_t>(qt));
        std::mt19937 rng(42 + qt);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (float& v : h_x) v = dist(rng);

        uint8_t* d_w = sycl::aligned_alloc_device<uint8_t>(256, h_w.size(), q);
        float* d_x = sycl::aligned_alloc_device<float>(256, h_x.size(), q);
        Q81BlockRaw* d_q8 = sycl::aligned_alloc_device<Q81BlockRaw>(256, static_cast<size_t>(T) * (K / 32), q);
        float* d_y = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(T) * N, q);
        int32_t* d_ids_bp = sycl::malloc_device<int32_t>(T, q);

        q.memcpy(d_w, h_w.data(), h_w.size());
        q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();
        launch_quantize_q8_1(q, d_x, d_q8, T * K);
        launch_gemv_q8_1(q, qt, d_w, d_q8, d_y, K, N, T, tbl);
        q.wait();

        std::vector<float> h_y(static_cast<size_t>(T) * N);
        q.memcpy(h_y.data(), d_y, h_y.size() * sizeof(float)).wait();
        std::vector<int32_t> ref_ids(T, 0);
        for (int t = 0; t < T; ++t) {
            int best = 0;
            float bv = h_y[static_cast<size_t>(t) * N];
            for (int r = 1; r < N; ++r) {
                if (h_y[static_cast<size_t>(t) * N + r] > bv) { bv = h_y[static_cast<size_t>(t) * N + r]; best = r; }
            }
            ref_ids[t] = best;
        }

        SyclBitplaneHead bp;
        bool built = bp.build(q, qt, d_w, K, N, tbl);
        bool ran = built && bp.exact_argmax(q, d_w, qt, d_x, d_q8, T, d_ids_bp, tbl);
        std::vector<int32_t> got_ids(T, -1);
        if (ran) q.memcpy(got_ids.data(), d_ids_bp, static_cast<size_t>(T) * sizeof(int32_t)).wait();

        int matches = 0;
        for (int t = 0; t < T; ++t) if (got_ids[t] == ref_ids[t]) ++matches;

        bp.reset();
        sycl::free(d_w, q);
        sycl::free(d_x, q);
        sycl::free(d_q8, q);
        sycl::free(d_y, q);
        sycl::free(d_ids_bp, q);

        char name[64], det[64];
        std::snprintf(name, sizeof(name), "bitplane_exact_argmax_qt%d", qt);
        std::snprintf(det, sizeof(det), "%d/%d exact", matches, T);
        report(name, ran && matches == T, det);
    }
}

void test_dflash_selector_parity(sycl::queue& q) {
    const int vocab = 1024, rank = 256;
    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> pred(static_cast<size_t>(vocab) * rank), succ(static_cast<size_t>(vocab) * rank);
    for (auto& v : pred) v = f32_to_bf16_rne(dist(rng));
    for (auto& v : succ) v = f32_to_bf16_rne(dist(rng));

    std::vector<DraftCand> cands(15 * 16);
    std::vector<uint8_t> cnt(15, 16);
    std::vector<float> gate(15 * rank);
    for (float& g : gate) g = dist(rng);
    for (int r = 0; r < 15; ++r) {
        for (int c = 0; c < 16; ++c) {
            cands[r * 16 + c] = {dist(rng) * 4.0f, static_cast<int32_t>((r * 37 + c * 19 + 7) % vocab)};
        }
    }

    const int32_t anchor = 42;
    int32_t cpu_ids[16] = {};
    float cpu_q[15 * 16] = {};
    HostDFlashSelector hsel;
    hsel.bind(pred.data(), succ.data(), rank, vocab);
    hsel.select_chain15(cands.data(), gate.data(), cpu_ids, cpu_q, anchor, cnt.data());

    uint16_t* d_pred = sycl::malloc_device<uint16_t>(pred.size(), q);
    uint16_t* d_succ = sycl::malloc_device<uint16_t>(succ.size(), q);
    DraftCand* d_cands = sycl::malloc_device<DraftCand>(cands.size(), q);
    uint8_t* d_cnt = sycl::malloc_device<uint8_t>(15, q);
    float* d_gate = sycl::malloc_device<float>(gate.size(), q);
    int32_t* d_ids = sycl::malloc_device<int32_t>(16, q);
    float* d_q = sycl::malloc_device<float>(15 * 16, q);
    int32_t* d_anc = sycl::malloc_device<int32_t>(1, q);

    q.memcpy(d_pred, pred.data(), pred.size() * sizeof(uint16_t));
    q.memcpy(d_succ, succ.data(), succ.size() * sizeof(uint16_t));
    q.memcpy(d_cands, cands.data(), cands.size() * sizeof(DraftCand));
    q.memcpy(d_cnt, cnt.data(), 15);
    q.memcpy(d_gate, gate.data(), gate.size() * sizeof(float));
    q.memcpy(d_anc, &anchor, sizeof(int32_t)).wait();

    launch_dflash_selector_chain15(q, d_pred, d_succ, d_cands, d_gate, d_ids, d_q, d_anc, rank, vocab, d_cnt);
    q.wait();
    int32_t gpu_ids[16] = {};
    q.memcpy(gpu_ids, d_ids, sizeof(gpu_ids)).wait();

    bool exact = true;
    for (int i = 0; i < 16; ++i) if (gpu_ids[i] != cpu_ids[i]) exact = false;

    sycl::free(d_pred, q);
    sycl::free(d_succ, q);
    sycl::free(d_cands, q);
    sycl::free(d_cnt, q);
    sycl::free(d_gate, q);
    sycl::free(d_ids, q);
    sycl::free(d_q, q);
    sycl::free(d_anc, q);
    report("dflash_selector_chain15_bit_exact", exact);
}

void test_sampling_top_k() {
    using namespace strata::glimmer::sycl_sampling;
    std::mt19937 rng(20261224);
    std::vector<float> logits(202048);
    std::iota(logits.begin(), logits.end(), -100000.0f);
    std::shuffle(logits.begin(), logits.end(), rng);
    const int n = static_cast<int>(logits.size());
    std::vector<Candidate> fast;
    bool exact = true;
    for (int k : {1, 20, 64, 256}) {
        for (float inv_t : {0.25f, 1.0f, 1.5f}) {
            if (!shortlist(logits.data(), n, k, inv_t, fast) || static_cast<int>(fast.size()) != k) {
                exact = false;
                continue;
            }
            const auto full = select_logits(logits.data(), n, 0, inv_t);
            for (int i = 0; i < k; ++i) {
                if (fast[i].id != full[i].id || fast[i].p != full[i].p) exact = false;
            }
        }
    }
    report("sampling_top_k_exact", exact);

    // Both a tied winner and a tie created by subtracting the maximum can
    // affect nth_element's choice or the order of equal probabilities.
    const float tied[] = {7.f, 7.f, 5.f, 5.f, 1.f};
    const float rounded[] = {1.e10f, 2.f, 1.f};
    const float boundary[] = {7.f, 5.f, 5.f, 1.f};
    report("sampling_top_k_fallback",
           !shortlist(tied, 5, 3, 1.f, fast) &&
           !shortlist(rounded, 3, 2, 1.f, fast) &&
           !shortlist(boundary, 4, 2, 1.f, fast) &&
           !shortlist(logits.data(), n, 0, 1.f, fast) &&
           !shortlist(logits.data(), n, 257, 1.f, fast) &&
           !shortlist(logits.data(), 16, 16, 1.f, fast));
}

void test_bmg_q4k_ffn(sycl::queue& q) {
    constexpr int H = 6656, I = 19968, T = 1024;
    constexpr size_t panel = static_cast<size_t>(T) * I;
    const auto& tbl = sycl_rt::iq_tables_of(0);
    auto* deq = sycl::aligned_alloc_device<uint16_t>(256, panel, q);
    bool ok = true;
    auto matrix = [&](int k, int n, uint32_t seed) {
        std::vector<uint8_t> packed;
        fill_random_quant_weights(12, n, k, packed, seed);
        auto* w = sycl::aligned_alloc_device<uint8_t>(256, packed.size(), q);
        q.memcpy(w, packed.data(), packed.size()).wait_and_throw();
        ok &= launch_repack_soa16(q, 12, w, deq, panel * sizeof(uint16_t), k, n);
        return w;
    };
    auto* gate = matrix(H, I, 42);
    auto* up = matrix(H, I, 56);
    auto* down = matrix(I, H, 79);
    constexpr int guard = 128;
    auto* act = sycl::aligned_alloc_device<uint16_t>(256, T * (H + I) + guard, q);
    auto* a = sycl::aligned_alloc_device<float>(256, panel, q);
    auto* b = sycl::aligned_alloc_device<float>(256, panel, q);
    std::mt19937 gen(88);
    std::vector<uint16_t> x(T * H);
    for (auto& v : x) v = f32_to_bf16_bits_dev((static_cast<int>(gen() % 1024) - 512) / 2048.0f);
    bool exact_mid = true, exact_out = true;
    for (int t : {65, 96, 127, 128, 129, 144, 145, 155, 163, 168, 169, 192, 193, 255, 256, 257, 384, 385,
                  448, 449, 512, 513, 641, 704, 705, 767, 768, 769, 896, 897, 960, 961, 992, 1023, 1024}) {
        auto* hidden = act + t * H;
        auto project = [&](const uint8_t* w, const uint16_t* input, int k, int n, float* out) {
            for (int j = 0; j < n; j += 1024) {
                int width = std::min(1024, n - j);
                ok &= launch_esimd_dequant_tile_bf16_vnni(q, 12, w, deq, j, width, k, tbl);
                launch_xmx_dense_gemm_bf16_vnni(q, deq, input, k, out + j, n, width, t, k, 1.0f, 0.0f, true);
            }
        };
        q.memcpy(act, x.data(), t * H * sizeof(uint16_t));
        project(gate, act, H, I, a);
        project(up, act, H, I, b);
        launch_swiglu_bf16(q, a, b, hidden, t * I);
        // Leave a guard after the hidden and output buffers to catch excess stores.
        std::vector<uint16_t> ref(t * I), mid(t * I + guard);
        std::vector<float> out(t * H), check(t * H + guard);
        q.memcpy(ref.data(), hidden, ref.size() * sizeof(uint16_t));
        project(down, hidden, I, H, b);
        q.memcpy(out.data(), b, out.size() * sizeof(float));
        q.memset(hidden, 0xff, mid.size() * sizeof(uint16_t));
        q.memset(b, 0xff, check.size() * sizeof(float));
        launch_bmg_q4k_gate_up(q, gate, up, act, hidden, deq, a, t);
        q.memcpy(mid.data(), hidden, mid.size() * sizeof(uint16_t));
        launch_bmg_q4k_down(q, down, hidden, deq, b, t);
        q.memcpy(check.data(), b, check.size() * sizeof(float)).wait_and_throw();
        exact_mid &= std::equal(ref.begin(), ref.end(), mid.begin());
        exact_out &= std::memcmp(out.data(), check.data(), out.size() * sizeof(float)) == 0;
        for (size_t j = 0; j < out.size(); ++j) exact_out &= std::isfinite(check[j]);
        for (int j = 0; j < guard; ++j) {
            exact_mid &= mid[ref.size() + j] == 0xffffu;
            uint32_t bits;
            std::memcpy(&bits, &check[out.size() + j], sizeof(bits));
            exact_out &= bits == 0xffffffffu;
        }
    }
    report("ffn_q4k_gate_up_tile_exact", ok && exact_mid);
    report("ffn_q4k_down_slice_exact", ok && exact_out);
// Compare the scheduled 16-row FFN kernel against the generic Q4_K
    // projection with the same packed weights and the same activations.
    auto* raw = sycl::aligned_alloc_device<Q81BlockRaw>(256, 16 * I / 32, q);
    auto* tiles = sycl::aligned_alloc_device<Q81Tile16>(256, I / 32, q);
    auto* split = sycl::aligned_alloc_device<Q81Tile16Split>(256, I / 32, q);
    std::vector<float> input(16 * I);
    for (float& v : input) v = (static_cast<int>(gen() % 2048) - 1024) / 512.0f;
    auto compare = [&](const uint8_t* w, int k, int n) {
        q.memcpy(a, input.data(), 16 * k * sizeof(float));
        launch_quantize_q8_1(q, a, raw, 16 * k);
        launch_pack_q8_1_tiles(q, raw, tiles, split, 16, k / 32);
        bool ran = launch_esimd_xmx_q8_1_soa16(q, 12, w, raw, tiles, split, a, k, n, 16, tbl);
        launch_bmg_q4k_linear16(q, w, tiles, b, k, n, tbl);
        std::vector<float> generic(16 * n), scheduled(16 * n);
        q.memcpy(generic.data(), a, 16 * n * sizeof(float));
        q.memcpy(scheduled.data(), b, 16 * n * sizeof(float)).wait_and_throw();
        return ran && std::memcmp(generic.data(), scheduled.data(), 16 * n * sizeof(float)) == 0;
    };
    report("ffn_q4k_paired_dpas_exact", ok && compare(gate, H, I) && compare(up, H, I) && compare(down, I, H));
    sycl::free(split, q);
    sycl::free(tiles, q);
    sycl::free(raw, q);

    sycl::free(a, q);
    sycl::free(b, q);
    sycl::free(act, q);
    sycl::free(gate, q);
    sycl::free(up, q);
    sycl::free(down, q);
    sycl::free(deq, q);
}

void test_bmg_tile_pack(sycl::queue& q) {
    constexpr int H = 6656, I = 19968;
    std::mt19937 gen(575);
    std::vector<float> data(16 * I * 2);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = (i / 32) % 13 ? (static_cast<int>(gen() % 8193) - 4096) / 128.0f : 0.0f;
    auto* x = sycl::aligned_alloc_device<float>(256, data.size(), q);
    auto* up = x + 16 * I;
    auto* blocks = sycl::aligned_alloc_device<Q81BlockRaw>(256, 16 * I / 32, q);
    auto* tiles = sycl::aligned_alloc_device<Q81Tile16>(256, I / 32, q);
    q.memcpy(x, data.data(), data.size() * sizeof(float));
    for (int width : {H, I}) {
        if (width == I) launch_swiglu_quant_q8_1(q, x, up, blocks, 16 * I, false);
        else launch_quantize_q8_1(q, x, blocks, 16 * H);
        launch_pack_q8_1_tiles(q, blocks, tiles, nullptr, 16, width / 32);
        std::vector<Q81Tile16> ref(width / 32), result(width / 32);
        const size_t bytes = ref.size() * sizeof(Q81Tile16);
        q.memcpy(ref.data(), tiles, bytes);
        q.memset(tiles, 0xff, bytes);
        launch_bmg_q4k_pack16(q, x, width == I ? up : nullptr, tiles);
        q.memcpy(result.data(), tiles, bytes).wait_and_throw();
        bool ok = true;
        for (size_t i = 0; i < ref.size(); ++i)
            ok &= std::memcmp(&ref[i], &result[i], offsetof(Q81Tile16, s0)) == 0;
        report(width == I ? "swiglu_q4k_tile16_exact" : "quant_q4k_tile16_exact", ok);

        for (int r = 0; r < 16; ++r) {
            auto* dst = blocks + r * (width / 32);
            if (width == I) launch_swiglu_quant_q8_1(q, x + r * I, up + r * I, dst, I, false);
            else launch_quantize_q8_1(q, x + r * H, dst, H);
        }
        launch_pack_q8_1_tiles(q, blocks, tiles, nullptr, 16, width / 32);
        q.memcpy(ref.data(), tiles, bytes);
        q.memset(tiles, 0xff, bytes);
        launch_bmg_q4k_pack16(q, x, width == I ? up : nullptr, tiles, VerifyWindow{16});
        q.memcpy(result.data(), tiles, bytes).wait_and_throw();
        ok = true;
        for (size_t i = 0; i < ref.size(); ++i)
            ok &= std::memcmp(&ref[i], &result[i], offsetof(Q81Tile16, s0)) == 0;
        report(width == I ? "verify_swiglu_tile16" : "verify_input_tile16", ok);
    }
    sycl::free(tiles, q);
    sycl::free(blocks, q);
    sycl::free(x, q);
}

void test_bmg_draft_conv(sycl::queue& q) {
    constexpr int H = 6656, T = 16, M = (T + 1) * H;
    std::vector<float> source(5 * M);
    std::mt19937 gen(1224);
    for (float& v : source) v = (static_cast<int>(gen() % 4096) - 2048) / 1024.0f;
    auto* x = sycl::aligned_alloc_device<float>(256, source.size(), q);
    auto* delta = x + M;
    auto* base = delta + M;
    auto* w = base + M;
    auto* res = w + M;
    auto* dst = sycl::aligned_alloc_device<float>(256, M, q);
    auto* q8 = sycl::aligned_alloc_device<Q81BlockRaw>(256, M / 32, q);
    // Row 17 selects the fallback. The convolution reads only current and
    // preceding rows, so the first 16 results must be unchanged.
    auto run = [&](int rows, int stage) {
        q.memcpy(x, source.data(), source.size() * sizeof(float));
        q.memset(dst, 0xff, M * sizeof(float));
        q.memset(q8, 0xff, M / 32 * sizeof(Q81BlockRaw));
        const int first = stage == 2 ? 1 : 0;
        if (stage == 0) {
            launch_dflash_conv_q8_1(q, x, delta, base, nullptr, q8, rows, H, 0);
        } else {
            launch_dflash_conv_add_rmsnorm_q8_1(q, res, x, delta, base, w, dst, first ? q8 : nullptr,
                                                 rows, H, 1, 1e-6f, first);
        }
        const size_t before = T * H * sizeof(float);
        const size_t after = (T - first) * H * sizeof(float);
        const size_t packed = (T - first) * H / 32 * sizeof(Q81BlockRaw);
        std::vector<uint8_t> out(before + after + packed);
        q.memcpy(out.data(), res, before);
        q.memcpy(out.data() + before, dst, after);
        q.memcpy(out.data() + before + after, q8, packed).wait_and_throw();
        return out;
    };
    for (int stage : {0, 1, 2}) {
        const auto ref = run(T + 1, stage);
        report(stage == 0 ? "draft_conv_q8_exact" : stage == 1 ? "draft_conv_add_norm_exact" :
               "draft_conv_add_norm_q8_exact", run(T, stage) == ref);
    }
    sycl::free(q8, q);
    sycl::free(dst, q);
    sycl::free(x, q);
}

void test_bmg_kv_prefill(sycl::queue& q) {
    constexpr int K = 6656, N = 256, MaxT = 1024;
    constexpr size_t bytes = N * (K / 256) * 144;
    std::vector<uint8_t> weights;
    fill_random_quant_weights(12, 2 * N, K, weights, 2401);
    auto* w = sycl::aligned_alloc_device<uint8_t>(256, weights.size(), q);
    auto* tile = sycl::aligned_alloc_device<uint16_t>(256, 2 * K * N, q);
    auto* x = sycl::aligned_alloc_device<uint16_t>(256, MaxT * K, q);
    auto* y = sycl::aligned_alloc_device<float>(256, MaxT * 2 * N + 16, q);
    std::mt19937 rng(2402);
    std::vector<uint16_t> input(MaxT * K);
    for (auto& v : input) v = f32_to_bf16_rne((static_cast<int>(rng() % 8193) - 4096) / 2048.0f);
    q.memcpy(w, weights.data(), weights.size());
    q.memcpy(x, input.data(), input.size() * sizeof(uint16_t));
    bool ok = launch_repack_soa16(q, 12, w, tile, 4 * K * N, K, 2 * N);
    for (const int t : {65, 155, 1024}) {
        std::vector<float> ref(2 * N * t + 16), packed(ref.size());
        const size_t size = ref.size() * sizeof(float);
        q.memset(y, 0xff, size);
        for (int j = 0; j != 2; ++j) {
            ok &= launch_esimd_dequant_tile_bf16_vnni(q, 12, w + bytes * j, tile, 0, N, K, sycl_rt::iq_tables_of(0));
            launch_xmx_dense_gemm_bf16_vnni(q, tile, x, K, y + j * N * t, N, N, t, K, 1.0f, 0.0f, true);
        }
        q.memcpy(ref.data(), y, size);
        q.memset(y, 0xff, size);
        launch_bmg_q4k_kv_prefill(q, w, w + bytes, x, tile, y, t);
        q.memcpy(packed.data(), y, size).wait_and_throw();
        for (int r = 0; r < t; ++r)
            for (int j = 0; j < 2; ++j)
                ok &= std::memcmp(&ref[(j * t + r) * N], &packed[(2 * r + j) * N], N * sizeof(float)) == 0;
        ok &= std::memcmp(&ref[t * 2 * N], &packed[t * 2 * N], 16 * sizeof(float)) == 0;
    }
    report("q4k_joined_kv_prefill_exact", ok);
    sycl::free(y, q);
    sycl::free(x, q);
    sycl::free(tile, q);
    sycl::free(w, q);
}

void test_q4k_qkvg(sycl::queue& q) {
    constexpr int K = 6656, Q = 4096, KV = 256, N = 2 * (Q + KV);
    constexpr size_t row_bytes = K / 256 * 144;
    std::vector<uint8_t> host;
    fill_random_quant_weights(12, N, K, host, 471);
    auto* w = sycl::aligned_alloc_device<uint8_t>(256, host.size(), q);
    auto* scratch = sycl::aligned_alloc_device<uint8_t>(256, 4u << 20, q);
    q.memcpy(w, host.data(), host.size());
    bool ok = launch_repack_soa16(q, 12, w, scratch, 4u << 20, K, N);
    auto* x = sycl::aligned_alloc_device<float>(256, 16 * K, q);
    auto* blocks = sycl::aligned_alloc_device<Q81BlockRaw>(256, 16 * K / 32, q);
    auto* tiles = sycl::aligned_alloc_device<Q81Tile16>(256, K / 32, q);
    auto* split = sycl::aligned_alloc_device<Q81Tile16Split>(256, K / 32, q);
    auto* out = sycl::aligned_alloc_device<float>(256, 16 * N + 32, q);
    std::mt19937 gen(15);
    std::vector<float> input(16 * K);
    for (float& v : input) v = (static_cast<int>(gen() % 8193) - 4096) / 2048.0f;
    q.memcpy(x, input.data(), input.size() * sizeof(float));
    const auto& tbl = sycl_rt::iq_tables_of(0);
    for (int t : {9, 15, 16}) {
        launch_quantize_q8_1(q, x, blocks, t * K);
        launch_pack_q8_1_tiles(q, blocks, tiles, split, t, K / 32);
        std::vector<float> ref(t * N + 32), actual(ref.size());
        const size_t bytes = ref.size() * sizeof(float);
        q.memset(out, 0xff, bytes);
        int start = 0;
        for (int width : {Q, KV, KV, Q}) {
            ok &= launch_esimd_xmx_q8_1_soa16(q, 12, w + start * row_bytes, blocks, tiles, split,
                                               out + start * t, K, width, t, tbl);
            start += width;
        }
        q.memcpy(ref.data(), out, bytes);
        q.memset(out, 0xff, bytes);
        launch_bmg_q4k_qkvg(q, w, w + Q * row_bytes, w + (Q + KV) * row_bytes, w + (Q + 2 * KV) * row_bytes,
                            blocks, tiles, split, out, out + Q * t, out + (Q + KV) * t, out + (Q + 2 * KV) * t, t);
        q.memcpy(actual.data(), out, bytes).wait_and_throw();
        ok &= std::memcmp(ref.data(), actual.data(), bytes) == 0;
        for (int i = 0; i < t * N; ++i) ok &= std::isfinite(actual[i]);
    }
    report("q4k_qkvg_separate_exact", ok);
    sycl::free(out, q);
    sycl::free(split, q);
    sycl::free(tiles, q);
    sycl::free(blocks, q);
    sycl::free(x, q);
    sycl::free(scratch, q);
    sycl::free(w, q);
}

void test_bmg_conversions(sycl::queue& q) {
    constexpr int H = 6656, I = 19968;
    constexpr size_t n = 65 * I;
    std::mt19937 gen(31);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> data(n * 2 + H * 2);
    for (float& v : data) v = dist(gen);
    float* res = sycl::aligned_alloc_device<float>(256, data.size(), q);
    float* branch = res + n;
    float* post = branch + n;
    float* next = post + H;
    float* out = sycl::aligned_alloc_device<float>(256, n, q);
    auto* quant = sycl::aligned_alloc_device<Q81BlockRaw>(256, H * 2, q);
    bool ok = true;
    for (int t : {1, 16, 64}) {
        const size_t bytes = t * H * sizeof(float);
        const size_t blocks = t * H / 32 * sizeof(Q81BlockRaw);
        auto run = [&](bool split) {
            q.memcpy(res, data.data(), data.size() * sizeof(float));
            if (split) {
                launch_residual_rmsnorm(q, res, branch, post, next, out, t, H, 1e-5f, 1e-6f);
                launch_quantize_q8_1(q, out, quant, t * H);
            } else {
                launch_residual_rmsnorm_q8_1(q, res, branch, post, next, out, quant, t, H, 1e-5f, 1e-6f);
            }
            std::vector<uint8_t> result(2 * bytes + blocks);
            q.memcpy(result.data(), res, bytes);
            q.memcpy(result.data() + bytes, out, bytes);
            q.memcpy(result.data() + 2 * bytes, quant, blocks).wait_and_throw();
            return result;
        };
        auto ref = run(true);
        q.memset(out, 0xff, bytes);
        q.memset(quant, 0xff, blocks);
        ok &= run(false) == ref;
        if (t == 16) {
            q.memcpy(res, data.data(), data.size() * sizeof(float));
            q.memset(out, 0xff, bytes);
            launch_bmg_residual_f32_16(q, res, branch, post, next, out, 1e-5f, 1e-6f);
            std::vector<uint8_t> check(2 * bytes);
            q.memcpy(check.data(), res, bytes);
            q.memcpy(check.data() + bytes, out, bytes).wait_and_throw();
            report("residual_f32_16_exact", std::memcmp(check.data(), ref.data(), check.size()) == 0);

            q.memcpy(res, data.data(), bytes);
            for (int i = 0; i < t * H; i += H)
                launch_residual_rmsnorm(q, res + i, branch + i, post, next, out + i, 1, H, 1e-5f, 1e-6f);
            q.memcpy(ref.data(), res, bytes);
            q.memcpy(ref.data() + bytes, out, bytes);
            q.memcpy(res, data.data(), bytes);
            q.memset(out, 0xff, bytes);
            launch_bmg_residual_f32_16(q, res, branch, post, next, out, 1e-5f, 1e-6f, VerifyWindow{16});
            q.memcpy(check.data(), res, bytes);
            q.memcpy(check.data() + bytes, out, bytes).wait_and_throw();
            report("verify_residual_tile16", std::memcmp(check.data(), ref.data(), check.size()) == 0);
        }
    }
    report("residual_q81_6656_exact", ok);

    // At 6656 columns the standalone quantizer changes at three rows.
    // Fused normalization must keep its single-row arithmetic through seven.
    std::vector<float> weights(H, 1.0f);
    weights[0] = 4.5f;
    weights[1] = 0.19488189f; // 5.5 * 4.5 / 127, near a rounding boundary
    q.memcpy(next, weights.data(), H * sizeof(float));
    q.fill(branch, 0.0f, 7 * H);
    auto short_rows = [&](int t) {
        q.fill(res, 1.0f, t * H);
        launch_residual_rmsnorm_q8_1(q, res, branch, post, next, out, quant, t, H, 1e-5f, 0.0f);
        std::vector<uint8_t> bytes(t * (H / 32) * sizeof(Q81BlockRaw));
        q.memcpy(bytes.data(), quant, bytes.size()).wait_and_throw();
        return bytes;
    };
    const auto single = short_rows(1);
    bool short_ok = true;
    for (int t = 2; t <= 7; ++t) {
        const auto batch = short_rows(t);
        for (int i = 0; i < t; ++i)
            short_ok &= std::memcmp(single.data(), batch.data() + i * single.size(), single.size()) == 0;
    }
    report("residual_q81_short_rows_exact", short_ok);
    auto* bf = sycl::aligned_alloc_device<uint16_t>(256, n, q);
    std::vector<uint16_t> ref(n), actual(n);
    q.memcpy(res, data.data(), 2 * n * sizeof(float));
    launch_swiglu_inplace(q, res, branch, n);
    launch_f32_to_bf16(q, res, bf, n);
    q.memcpy(ref.data(), bf, n * sizeof(uint16_t));
    q.memcpy(res, data.data(), n * sizeof(float));
    q.memset(bf, 0xff, n * sizeof(uint16_t));
    launch_swiglu_bf16(q, res, branch, bf, n);
    q.memcpy(actual.data(), bf, n * sizeof(uint16_t)).wait_and_throw();
    report("swiglu_bf16_exact", ref == actual);
    ok = true;
    for (int t : {65, 161}) {
        const size_t count = t * H;
        std::vector<float> plain(count), fused(count);
        q.memcpy(res, data.data(), data.size() * sizeof(float));
        launch_residual_rmsnorm(q, res, branch, post, next, out, t, H, 1e-5f, 1e-6f);
        launch_f32_to_bf16(q, out, bf, count);
        q.memcpy(ref.data(), bf, count * sizeof(uint16_t));
        q.memcpy(plain.data(), res, count * sizeof(float));
        q.memcpy(res, data.data(), count * sizeof(float));
        q.memset(bf, 0xff, count * sizeof(uint16_t));
        launch_bmg_residual_bf16_6656(q, res, branch, post, next, bf, out, t, 1e-5f, 1e-6f);
        q.memcpy(actual.data(), bf, count * sizeof(uint16_t));
        q.memcpy(fused.data(), res, count * sizeof(float)).wait_and_throw();
        ok &= std::memcmp(plain.data(), fused.data(), count * sizeof(float)) == 0 &&
              std::memcmp(ref.data(), actual.data(), count * sizeof(uint16_t)) == 0;
    }
    report("residual_bf16_6656_exact", ok);

    sycl::free(bf, q);
    sycl::free(quant, q);
    sycl::free(out, q);
    sycl::free(res, q);
}

void test_solo_attention(sycl::queue& q) {
    const int n_head = 32, head_dim = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    struct Case { const char* name; int pos0; int sw_win; int kv_cap; int rows; int splits; bool draft = false; };
    const Case cases[] = {
        {"esimd_flash_prefill_global_causal", 0, 0, 256, 96, 0},
        {"esimd_flash_prefill_swa_ring", 180, 128, 256, 96, 0},
        {"esimd_flash_prefill_partial_tile", 97, 0, 256, 96, 0},
        {"esimd_flash_prefill_swa_odd_wrap", 282, 128, 288, 96, 0},
        {"esimd_flash_prefill_swa_partial_rows", 3069, 2048, 3072, 155, 0},
        {"esimd_flash_prefill_global_partial_rows", 1035, 0, 1280, 163, 0},
        {"split_fp16_empty_splits", 0, 0, 64, 16, 8},
        {"split_fp16_global", 4091, 0, 4160, 16, 8},
        {"split_fp16_swa_partial", 351, 2048, 3072, 16, 2},
        {"split_fp16_global_partial", 1487, 0, 1536, 13, 8},
        {"split_fp16_global_eight", 4096, 0, 4160, 8, 8},
        {"split_fp16_swa_wrap", 3069, 2048, 3072, 64, 2},
        {"split_fp16_swa_verify", 4109, 2048, 3072, 16, 2},
        {"split_fp16_swa_max_tail", 3069, 2048, 3072, 16, 2},
        {"split_fp16_swa_short", 27, 2048, 3072, 16, 2},
        {"split_fp16_draft_short", 3, 2048, 2080, 16, 8, true},
        {"split_fp16_swa_far_wrap", 32741, 2048, 3072, 16, 2},
        {"split_fp16_global_stage_limit", 8176, 0, 8192, 16, 8},
        {"split_fp16_draft_wrap", 4239, 2048, 2080, 16, 8, true},
        {"esimd_flash_prefill_global_chunk", 3072, 0, 4096, 1024, 0},
        {"esimd_flash_prefill_swa_chunk", 3072, 2048, 3072, 1024, 0},
    };
    for (const auto& c : cases) {
        const int T = c.rows;
        const int n_kv = c.draft ? 8 : 2;
        std::vector<float> h_q(static_cast<size_t>(T) * n_head * head_dim);
        std::vector<uint16_t> h_k(static_cast<size_t>(c.kv_cap) * n_kv * head_dim);
        std::vector<uint16_t> h_v(static_cast<size_t>(c.kv_cap) * n_kv * head_dim);
        for (float& x : h_q) x = dist(rng);
        for (auto& x : h_k) x = f32_to_fp16_bits_dev(dist(rng));
        for (auto& x : h_v) x = f32_to_fp16_bits_dev(dist(rng));

        float* d_q = sycl::aligned_alloc_device<float>(256, h_q.size(), q);
        uint16_t* d_k = sycl::aligned_alloc_device<uint16_t>(256, h_k.size(), q);
        uint16_t* d_v = sycl::aligned_alloc_device<uint16_t>(256, h_v.size(), q);
        float* d_out = sycl::aligned_alloc_device<float>(256, h_q.size(), q);
        int* d_pos = sycl::malloc_device<int>(1, q);
        q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        q.memcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t));
        q.memcpy(d_v, h_v.data(), h_v.size() * sizeof(uint16_t));
        q.memcpy(d_pos, &c.pos0, sizeof(int)).wait();

        const int width = n_head * head_dim;
        bool ran = true;
        std::vector<float> h_out(h_q.size());
        if (c.splits == 0) {
            ran = launch_esimd_flash_prefill_gqa16(
                q, KvCacheFmt::Fp16, d_q, d_k, d_v, d_out, d_pos, T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, scale);
            q.memcpy(h_out.data(), d_out, h_out.size() * sizeof(float)).wait_and_throw();
            // Same K/V, linear storage. In the global cases the dynamic
            // path uses a positive capacity and the model passes zero.
            if ((c.sw_win == 2048 && c.kv_cap == 3072) || c.sw_win == 0) {
                const int stride = n_kv * head_dim;
                const size_t count = static_cast<size_t>(c.pos0 + T) * stride;
                auto linear = [&](const std::vector<uint16_t>& ring) {
                    std::vector<uint16_t> buf(count);
                    for (int p = 0; p < c.pos0 + T; ++p)
                        std::copy_n(ring.data() + (p % c.kv_cap) * stride, stride, buf.data() + p * stride);
                    auto* dst = sycl::aligned_alloc_device<uint16_t>(256, count, q);
                    q.memcpy(dst, buf.data(), count * sizeof(uint16_t)).wait_and_throw();
                    return dst;
                };
                auto* flat_k = linear(h_k);
                auto* flat_v = linear(h_v);
                std::vector<float> actual(h_out.size());
                const size_t bytes = actual.size() * sizeof(float);
                q.memset(d_out, 0xff, bytes);
                ran &= launch_esimd_flash_prefill_gqa16(
                    q, KvCacheFmt::Fp16, d_q, flat_k, flat_v, d_out, d_pos, T, n_head, n_kv, head_dim, c.sw_win, 0, scale);
                q.memcpy(actual.data(), d_out, bytes).wait_and_throw();
                ran &= std::memcmp(h_out.data(), actual.data(), bytes) == 0;
                sycl::free(flat_k, q);
                sycl::free(flat_v, q);
            }
        } else {
            const size_t parts = static_cast<size_t>(T) * n_head * c.splits;
            float* scratch = sycl::aligned_alloc_device<float>(256, parts * (head_dim + 2), q);
            float* m = scratch + parts * head_dim;
            auto run = [&](int row, int count) {
                if (c.draft) {
                    // DFlash attends to the entire block, even when testing rows one at a time.
                    launch_dflash_attention_fp16(q, d_q + row * width, d_k, d_v, d_out + row * width,
                                                 scratch, m, m + parts, d_pos, count, n_head, n_kv, head_dim,
                                                 c.sw_win, c.kv_cap, scale, c.splits);
                    return;
                }
                q.fill(d_pos, c.pos0 + row, 1);
                launch_solo_attention(q, KvCacheFmt::Fp16, d_q + row * width, d_k, d_v, d_out + row * width,
                                      scratch, m, m + parts, d_pos, count, n_head, n_kv, head_dim,
                                      c.sw_win, c.sw_win ? c.kv_cap : 0, scale, c.splits);
            };
            if (!c.draft && sycl_rt::device_info(0).is_bmg) {
                const int first = c.sw_win ? std::max(0, c.pos0 + 1 - c.sw_win) : 0;
                launch_bmg_prefetch_kv(q, d_k, d_v, first, c.pos0 + T, c.sw_win ? c.kv_cap : 0);
            }
            run(0, T);
            const size_t bytes = h_out.size() * sizeof(float);
            q.memcpy(h_out.data(), d_out, bytes).wait_and_throw();
            if (!c.draft && T == 16 && sycl_rt::device_info(0).is_bmg) {
                const int cap = c.sw_win ? c.kv_cap : 0;
                const int first = c.sw_win ? std::max(0, c.pos0 + 1 - c.sw_win) : 0;
                const int length = c.pos0 + T - first;
                const int span = length * 512;
                auto* stage = sycl::aligned_alloc_device<float>(256, span + 16, q);
                auto run_stage = [&](int count, const float* gate, Q81BlockRaw* raw, Q81Tile16* tiles) {
                    q.fill(d_pos, c.pos0, 1);
                    launch_solo_attention(q, KvCacheFmt::Fp16, d_q, d_k, d_v, d_out, scratch, m, m + parts,
                                          d_pos, count, n_head, n_kv, head_dim, c.sw_win, cap, scale, c.splits,
                                          gate, raw, stage, first, length - T + count, tiles);
                };
                std::vector<float> staged(h_out.size());
                for (int count : {16, 1}) {
                    if (count == 1 && !c.sw_win) continue;
                    q.memset(d_out, 0xff, bytes);
                    const int end = (length - T + count) * 512;
                    q.fill(stage + end, 1234.0f, 16);
                    run_stage(count, nullptr, nullptr, nullptr);
                    std::vector<float> sentinel(16);
                    q.memcpy(sentinel.data(), stage + end, sentinel.size() * sizeof(float));
                    q.memcpy(staged.data(), d_out, count * width * sizeof(float)).wait_and_throw();
                    ran &= std::memcmp(h_out.data(), staged.data(), count * width * sizeof(float)) == 0;
                    for (float v : sentinel) ran &= v == 1234.0f;
                }
                const int blocks = width / 32;
                auto* raw = sycl::aligned_alloc_device<Q81BlockRaw>(256, T * blocks, q);
                auto* tiles = sycl::aligned_alloc_device<Q81Tile16>(256, blocks, q);
                std::vector<Q81Tile16> ref(blocks), actual(blocks);
                const size_t n = blocks * sizeof(Q81Tile16);
                run_stage(T, d_q, raw, nullptr);
                launch_pack_q8_1_tiles(q, raw, tiles, nullptr, T, blocks);
                q.memcpy(ref.data(), tiles, n);
                q.memset(tiles, 0xff, n);
                run_stage(T, d_q, nullptr, tiles);
                q.memcpy(actual.data(), tiles, n).wait_and_throw();
                bool exact = true;
                for (int j = 0; j < blocks; ++j)
                    exact &= std::memcmp(&actual[j], &ref[j], offsetof(Q81Tile16, s0)) == 0;
                report((std::string(c.name) + "_direct_tile").c_str(), exact);
                sycl::free(tiles, q);
                sycl::free(raw, q);
                sycl::free(stage, q);
            }
            // Verifying a block must give the same values as decoding each row separately.
            q.memset(d_out, 0xff, bytes);
            for (int row = 0; row < T; ++row) run(row, 1);
            std::vector<float> one(h_out.size());
            q.memcpy(one.data(), d_out, bytes).wait_and_throw();
            ran &= std::memcmp(one.data(), h_out.data(), bytes) == 0;
            sycl::free(scratch, q);
        }

        float max_err = 0.0f;
        for (int row : {0, 1, 15, 31, 63, T - 1}) {
            if (row >= T) continue;
            const int end_p = c.draft ? c.pos0 : c.pos0 + row + 1;
            const int beg_p = (c.sw_win > 0 && end_p > c.sw_win) ? (end_p - c.sw_win) : 0;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / (n_head / n_kv);
                std::vector<double> scores(static_cast<size_t>(end_p - beg_p));
                double mx = -1e300;
                for (int p = beg_p; p < end_p; ++p) {
                    const int slot = p % c.kv_cap;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        const double qv = h_q[(static_cast<size_t>(row) * n_head + h) * head_dim + d];
                        const double kv = fp16_bits_to_f32(h_k[(static_cast<size_t>(slot) * n_kv + kvh) * head_dim + d]);
                        dot += qv * kv;
                    }
                    const double s = dot * scale;
                    scores[static_cast<size_t>(p - beg_p)] = s;
                    if (s > mx) mx = s;
                }
                double sum_e = 0.0;
                for (double& s : scores) { s = std::exp(s - mx); sum_e += s; }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int p = beg_p; p < end_p; ++p) {
                        const int slot = p % c.kv_cap;
                        const double vv = fp16_bits_to_f32(h_v[(static_cast<size_t>(slot) * n_kv + kvh) * head_dim + d]);
                        acc += scores[static_cast<size_t>(p - beg_p)] * vv;
                    }
                    const float ref = static_cast<float>(acc / sum_e);
                    const float got = h_out[(static_cast<size_t>(row) * n_head + h) * head_dim + d];
                    max_err = std::isfinite(got) ? std::max(max_err, std::fabs(ref - got)) : INFINITY;
                }
            }
        }
        sycl::free(d_q, q);
        sycl::free(d_k, q);
        sycl::free(d_v, q);
        sycl::free(d_out, q);
        sycl::free(d_pos, q);
        char det[64];
        std::snprintf(det, sizeof(det), "max_err=%.2e%s", max_err, !ran ? ", attention mismatch" : "");
        report(c.name, ran && max_err < (c.splits ? 1e-5f : 2e-3f), det);
    }
}

void test_w3_gemm2_jobs(sycl::queue& q) {
    if (!sycl_kernels::w3::has_feature(sycl_kernels::w3::kW3Gemm2Jobs)) {
        report("w3_gemm2_jobs_skip", true, "non-BMG or disabled");
        return;
    }
    constexpr int K = 6656;
    constexpr int Ns[4] = {4096, 256, 256, 4096};
    const int qtypes[4] = {12, 21, 16, 17};  // RawQ4_K, RawIQ3_S, RawIQ2_XXS, RawIQ2_XS
    const char* qnames[4] = {"w3_gemm2_jobs_q4k", "w3_gemm2_jobs_iq3s", "w3_gemm2_jobs_iq2xxs", "w3_gemm2_jobs_iq2xs"};

    std::mt19937 rng(20261226);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> hx(16 * K);
    for (float& v : hx) v = dist(rng);

    const size_t act_cap = sycl_kernels::w3::raw_act2_bytes(16, K);
    auto* d_x = sycl::aligned_alloc_device<float>(64, hx.size(), q);
    auto* d_act = sycl::aligned_alloc_device<uint8_t>(64, act_cap, q);
    q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait();

    float* d_y_jobs[4] = {};
    float* d_y_ref[4] = {};
    for (int i = 0; i < 4; ++i) {
        d_y_jobs[i] = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(16) * Ns[i], q);
        d_y_ref[i] = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(16) * Ns[i], q);
    }

    for (int qi = 0; qi < 4; ++qi) {
        const int qt = qtypes[qi];
        uint8_t* d_w[4] = {};
        for (int i = 0; i < 4; ++i) {
            std::vector<uint8_t> hw;
            fill_random_quant_weights(qt, Ns[i], K, hw, 700 + qi * 10 + i);
            d_w[i] = sycl::aligned_alloc_device<uint8_t>(64, hw.size() + 64u, q);
            q.memcpy(d_w[i], hw.data(), hw.size());
        }
        q.wait();

        bool ok = true;
        double worst_rel = 0.0;
        std::vector<float> row0_m1[4];
        for (int M : {1, 16}) {
            ok &= sycl_kernels::w3::launch_raw_quantize_q8k(q, d_x, d_act, act_cap, M, K);
            sycl_kernels::w3::RawJobSpec specs[4];
            for (int i = 0; i < 4; ++i) specs[i] = {d_w[i], d_y_jobs[i], Ns[i]};
            ok &= sycl_kernels::w3::launch_raw_gemm_jobs(q, qt, d_act, M, K, specs, 4);
            for (int i = 0; i < 4; ++i) {
                ok &= sycl_kernels::w3::launch_raw_gemm(q, qt, d_w[i], d_act, d_y_ref[i], M, Ns[i], K);
            }
            q.wait_and_throw();

            for (int i = 0; i < 4; ++i) {
                const size_t n = static_cast<size_t>(M) * Ns[i];
                std::vector<float> got(n), ref(n);
                q.memcpy(got.data(), d_y_jobs[i], n * sizeof(float));
                q.memcpy(ref.data(), d_y_ref[i], n * sizeof(float));
                q.wait();
                double num = 0.0, den = 0.0;
                for (size_t k = 0; k < n; ++k) {
                    const double d = static_cast<double>(got[k]) - static_cast<double>(ref[k]);
                    num += d * d;
                    den += static_cast<double>(ref[k]) * static_cast<double>(ref[k]);
                }
                const double rel = std::sqrt(num / std::max(den, 1e-30));
                worst_rel = std::max(worst_rel, rel);
                ok &= (rel < 1e-5);
                if (M == 1) {
                    row0_m1[i].assign(got.begin(), got.begin() + Ns[i]);
                } else {
                    ok &= (std::memcmp(row0_m1[i].data(), got.data(), static_cast<size_t>(Ns[i]) * sizeof(float)) == 0);
                }
            }
        }
        for (int i = 0; i < 4; ++i) sycl::free(d_w[i], q);
        char det[96];
        std::snprintf(det, sizeof(det), "worst_rel_l2=%.2e, M1==M16[0] bit-exact", worst_rel);
        report(qnames[qi], ok, det);
    }

    for (int i = 0; i < 4; ++i) {
        sycl::free(d_y_jobs[i], q);
        sycl::free(d_y_ref[i], q);
    }
    sycl::free(d_act, q);
    sycl::free(d_x, q);
}

void test_w2_extra_prefill(sycl::queue& q, const sycl_rt::SyclIqTables& tbl) {
    if (!w2_prefill_active()) {
        report("w2_extra_prefill_skip", true, "non-Xe2 or disabled");
        return;
    }
    constexpr int M = 96, N = 128, K = 512;
    std::mt19937 rng(20261231);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> hx(static_cast<size_t>(M) * K);
    for (float& v : hx) v = dist(rng);

    const size_t act_cap = w2_q8k_act2_bytes(M, K);
    auto* d_x = sycl::aligned_alloc_device<float>(64, hx.size(), q);
    auto* d_act = sycl::aligned_alloc_device<uint8_t>(64, act_cap, q);
    auto* d_y = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(M) * N, q);
    auto* d_scratch = sycl::aligned_alloc_device<uint8_t>(64, 4u * 1024u * 1024u, q);
    q.memcpy(d_x, hx.data(), hx.size() * sizeof(float)).wait();
    bool ok_q = launch_w2_quantize_q8k(q, d_x, d_act, act_cap, M, K);
    q.wait();

    struct Case { int qt; const char* name; float alpha; };
    const Case cases[] = {
        {8,  "w2_prefill_q8_0",   1.0f},
        {11, "w2_prefill_q3_k",   1.0f},
        {40, "w2_prefill_nvfp4",  0.73f},
        {42, "w2_prefill_q2_0",   1.0f},
    };
    for (const auto& c : cases) {
        std::vector<uint8_t> hw;
        fill_random_quant_weights(c.qt, N, K, hw, 8800u + static_cast<uint32_t>(c.qt));
        const size_t rb = row_byte_size(static_cast<uint32_t>(c.qt), K);
        std::vector<float> w_ref(static_cast<size_t>(N) * K);
        for (int r = 0; r < N; ++r) dequant_row(c.qt, hw.data() + static_cast<size_t>(r) * rb, w_ref.data() + static_cast<size_t>(r) * K, K);

        auto* d_w = sycl::aligned_alloc_device<uint8_t>(256, hw.size(), q);
        q.memcpy(d_w, hw.data(), hw.size()).wait();
        bool ok = ok_q && launch_repack_soa16(q, c.qt, d_w, d_scratch, 4u * 1024u * 1024u, K, N);
        ok &= launch_w2_kquant_prefill_soa16(q, c.qt, d_w, d_act, d_y, M, N, K, c.alpha);
        q.wait_and_throw();

        std::vector<float> got(static_cast<size_t>(M) * N);
        q.memcpy(got.data(), d_y, got.size() * sizeof(float)).wait();

        double num = 0.0, den = 0.0;
        for (int t = 0; t < M; ++t) {
            for (int r = 0; r < N; ++r) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += static_cast<double>(w_ref[static_cast<size_t>(r) * K + k]) * hx[static_cast<size_t>(t) * K + k];
                ref *= static_cast<double>(c.alpha);
                const double g = static_cast<double>(got[static_cast<size_t>(t) * N + r]);
                if (!std::isfinite(g)) { ok = false; break; }
                num += (g - ref) * (g - ref);
                den += ref * ref;
            }
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
        char det[96];
        std::snprintf(det, sizeof(det), "rel_l2=%.2e alpha=%.2f", rel_l2, c.alpha);
        report(c.name, ok && rel_l2 < 1.5e-2, det);
        sycl::free(d_w, q);
    }
    sycl::free(d_scratch, q);
    sycl::free(d_y, q);
    sycl::free(d_act, q);
    sycl::free(d_x, q);
    (void)tbl;
}

void test_paged_split_kv(sycl::queue& q) {
    constexpr int B = 4, n_head = 32, n_kv = 2, head_dim = 128, page_size = 64, max_pages = 8, total_pages = 32;
    constexpr int q_dim = n_head * head_dim, kv_dim = n_kv * head_dim;
    std::mt19937 rng(11903);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<float> h_q(B * q_dim), h_gate(B * q_dim);
    for (float& v : h_q) v = dist(rng);
    for (float& v : h_gate) v = dist(rng);
    std::vector<uint16_t> h_k(static_cast<size_t>(total_pages) * page_size * kv_dim);
    std::vector<uint16_t> h_v(static_cast<size_t>(total_pages) * page_size * kv_dim);
    for (auto& v : h_k) v = sycl::bit_cast<uint16_t>(sycl::half(dist(rng)));
    for (auto& v : h_v) v = sycl::bit_cast<uint16_t>(sycl::half(dist(rng)));

    std::vector<int32_t> h_sids = {0, 1, 2, 3};
    std::vector<int32_t> h_spos = {65, 191, 319, 447};
    std::vector<int32_t> h_pt(B * max_pages, 0);
    for (int s = 0; s < B; ++s) {
        for (int p = 0; p < max_pages; ++p) h_pt[s * max_pages + p] = (s * max_pages + p) % total_pages;
    }

    auto* d_q = sycl::aligned_alloc_device<float>(64, h_q.size(), q);
    auto* d_gate = sycl::aligned_alloc_device<float>(64, h_gate.size(), q);
    auto* d_k = sycl::aligned_alloc_device<uint16_t>(64, h_k.size(), q);
    auto* d_v = sycl::aligned_alloc_device<uint16_t>(64, h_v.size(), q);
    auto* d_sids = sycl::malloc_device<int32_t>(B, q);
    auto* d_spos = sycl::malloc_device<int32_t>(B, q);
    auto* d_pt = sycl::malloc_device<int32_t>(h_pt.size(), q);
    auto* d_o1 = sycl::aligned_alloc_device<float>(64, h_q.size(), q);
    auto* d_o4 = sycl::aligned_alloc_device<float>(64, h_q.size(), q);
    auto* d_po = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(B) * n_head * 8u * head_dim, q);
    auto* d_pm = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(B) * n_head * 8u, q);
    auto* d_pl = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(B) * n_head * 8u, q);

    q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
    q.memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
    q.memcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t));
    q.memcpy(d_v, h_v.data(), h_v.size() * sizeof(uint16_t));
    q.memcpy(d_sids, h_sids.data(), B * sizeof(int32_t));
    q.memcpy(d_spos, h_spos.data(), B * sizeof(int32_t));
    q.memcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t)).wait();

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    launch_gqa_paged_batched_decode(q, KvCacheFmt::Fp16, d_q, d_k, d_v, d_gate, d_o1,
                                    d_sids, d_spos, d_pt, max_pages, page_size,
                                    B, n_head, n_kv, head_dim, 0, 0, scale, nullptr, nullptr, nullptr, nullptr, 1);
    launch_gqa_paged_batched_decode(q, KvCacheFmt::Fp16, d_q, d_k, d_v, d_gate, d_o4,
                                    d_sids, d_spos, d_pt, max_pages, page_size,
                                    B, n_head, n_kv, head_dim, 0, 0, scale, nullptr, d_po, d_pm, d_pl, 4);
    q.wait_and_throw();

    std::vector<float> o1(h_q.size()), o4(h_q.size());
    q.memcpy(o1.data(), d_o1, o1.size() * sizeof(float));
    q.memcpy(o4.data(), d_o4, o4.size() * sizeof(float)).wait();
    float max_err = 0.0f;
    for (size_t i = 0; i < o1.size(); ++i) {
        if (!std::isfinite(o4[i])) { max_err = INFINITY; break; }
        max_err = std::max(max_err, std::fabs(o1[i] - o4[i]));
    }
    for (auto* p : {d_q, d_gate, d_o1, d_o4, d_po, d_pm, d_pl}) sycl::free(p, q);
    sycl::free(d_k, q); sycl::free(d_v, q);
    sycl::free(d_sids, q); sycl::free(d_spos, q); sycl::free(d_pt, q);
    char det[64];
    std::snprintf(det, sizeof(det), "max_err=%.2e", max_err);
    report("paged_split_kv_pr11903", max_err < 1e-4f, det);
}

void test_sampling_fast_parity() {
    using namespace strata::glimmer::sycl_sampling;
    std::mt19937 rng(20261231);
    std::normal_distribution<float> norm(0.0f, 3.0f);
    std::vector<float> lg(4096);
    for (float& x : lg) x = norm(rng);
    lg[1234] = 18.0f;
    lg[42] = 17.5f;
    lg[777] = 16.9f;
    bool ok = true;
    for (int top_k : {0, 20, 300}) {
        for (float top_p : {0.95f, 1.0f}) {
            for (float min_p : {0.0f, 0.05f}) {
                std::vector<Candidate> fast;
                filter_distribution_fast(lg.data(), static_cast<int>(lg.size()), 1.0f, top_k, top_p, min_p, fast);
                auto ref = select_logits(lg.data(), static_cast<int>(lg.size()), top_k, 1.0f);
                double sum = 0.0;
                for (auto& c : ref) { c.p = std::exp(c.p); sum += c.p; }
                for (auto& c : ref) c.p = static_cast<float>(c.p / sum);
                if (min_p > 0.0f && !ref.empty()) {
                    const float th = min_p * ref[0].p;
                    size_t k = 1; while (k < ref.size() && ref[k].p >= th) ++k; ref.resize(k);
                }
                if (top_p < 1.0f && !ref.empty()) {
                    double cum = 0.0; size_t k = 0;
                    for (; k < ref.size(); ++k) { cum += ref[k].p; if (cum >= top_p) { ++k; break; } }
                    ref.resize(std::max<size_t>(1, k));
                }
                double fsum = 0.0; for (const auto& c : ref) fsum += c.p;
                for (auto& c : ref) c.p = static_cast<float>(c.p / fsum);
                std::vector<float> pf(lg.size(), 0.0f), pr(lg.size(), 0.0f);
                for (const auto& c : fast) pf[static_cast<size_t>(c.id)] = c.p;
                for (const auto& c : ref)  pr[static_cast<size_t>(c.id)] = c.p;
                for (size_t i = 0; i < lg.size(); ++i) {
                    if (std::fabs(pf[i] - pr[i]) > 1e-5f) ok = false;
                }
            }
        }
    }
    report("sampling_fast_202k_parity", ok);
}

} // namespace

int main(int argc, char** argv) {
    sycl_rt::ensure_sycl_env_init();
    bool do_spills = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--spills") do_spills = true;
    }

    const int ndev = sycl_rt::device_count();
    if (ndev <= 0) {
        std::fprintf(stderr, "No Intel SYCL GPU found!\n");
        return 1;
    }
    const auto& di = sycl_rt::device_info(0);
    std::printf("=== strata-glimmer SYCL Unit Tests ===\n");
    std::printf("Device 0: %s (%s, %.2f GiB VRAM, %u EUs)\n",
                di.name.c_str(), sycl_rt::arch_class_name(0),
                static_cast<double>(di.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                di.max_compute_units);

    auto& q = sycl_rt::queue_of(0);
    const auto& tbl = sycl_rt::iq_tables_of(0);

    test_verify_activations(q);
    test_kv5_causal(q);
    test_all_quant_formats(q, tbl);
    test_sg32_norm_q8(q);
    test_dense_xmx_gemm(q);
    test_bitplane_head(q, tbl);
    test_dflash_selector_parity(q);
    test_sampling_top_k();
    test_bmg_q4k_ffn(q);
    test_bmg_tile_pack(q);
    test_bmg_draft_conv(q);
    test_q4k_qkvg(q);
    test_bmg_kv_prefill(q);
    test_bmg_conversions(q);
    test_solo_attention(q);
    test_w3_gemm2_jobs(q);
    test_w2_extra_prefill(q, tbl);
    test_paged_split_kv(q);
    test_sampling_fast_parity();

    if (do_spills) {
        const size_t total_spill = sycl_rt::audit_all_bundle_spills(0, true);
        report("aot_zero_register_spill", total_spill == 0,
               "total_spill=" + std::to_string(total_spill) + " B");
    }

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
