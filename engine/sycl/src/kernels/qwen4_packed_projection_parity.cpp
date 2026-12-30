#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
#include "b60_mtp_q8_cache.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#endif
#include "../qwen4_bmg.hpp"
#include "strata/kernels/native_mmvq.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kqp_b70.hpp"
#include "qwen4_moe_down.hpp"
#include "qwen4_qsa_prepare.hpp"
#include "qwen4_ple_window.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/kv_q8.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/qsa_select.hpp"
#endif
#endif
#else
#ifdef STRATA_Q4_LITE
#include "b60_mtp_q8_cache.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#endif
#include "../qwen4_bmg.hpp"
#include "strata/kernels/native_mmvq.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/dflash2.hpp"
#include "strata/kqp_b70.hpp"
#ifdef STRATA_Q4_LITE
#include "qwen4_qsa_prepare.hpp"
#include "qwen4_ple_window.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/kv_q8.hpp"
#endif
#endif
#endif
#include "strata/kernels/native_qsa.hpp"
#ifdef STRATA_Q4_LITE
#if defined(STRATA_XMX_SG16)
#include "strata/kqp_b70.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "qwen4_output_prefetch.hpp"
#endif
#endif
#include "strata/kernels/bf16_gemv.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/verify_kernels.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#ifdef STRATA_Q4_LITE
#include <cstdlib>
#endif
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
#ifdef STRATA_Q4_LITE

#if defined(STRATA_XMX_SG16)
// Check the active chunk data as well as the quantized output. Poison the
// unused chunks and padding between rows to catch a tight stride by mistake.
static bool check_qsa_merge(sycl::queue& q) {
    constexpr int rows = 8, heads = 16, dim = 256, cells = 4096, pages = cells / 4;
    constexpr int cap = 2051, elements = rows * heads * dim, pool_size = cells * 2 * dim;
    const auto shape = k::qsa_real_shapes();
    if (shape.n_head != heads || shape.n_head_kv != 2 || shape.head_dim != dim || shape.page_size != 4 ||
        k::qsa_selection_width(cells, shape) != cap)
        return false;
    const size_t span = k::qsa_decode_attn_scratch_floats(cap, shape);
    const size_t bytes = k::native_q8_1_bytes(heads * dim, rows);
    std::vector<void*> allocations;
    auto take = [&]<typename T>(size_t n) {
        T* p = sycl::aligned_alloc_shared<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        allocations.push_back(p);
        return p;
    };
    auto* kv = take.operator()<int8_t>(2 * pool_size);
    auto* scales = take.operator()<uint16_t>(2 * pool_size / 64);
    auto* table = take.operator()<int32_t>(pages);
    auto* query = take.operator()<float>(3 * elements);
    auto* gate = query + elements;
    auto* ids = take.operator()<int32_t>(rows * cap);
    auto* steps = take.operator()<int32_t>(rows * k::kStepCount);
    auto* attn = take.operator()<float>(elements);
    auto* original = take.operator()<float>(rows * span + 32);
    auto* fused = take.operator()<float>(rows * span + 32);
    auto* ref = take.operator()<uint8_t>(bytes + 64);
    auto* got = take.operator()<uint8_t>(bytes + 64);

    std::mt19937 random(112);
    for (int i = 0; i < 2 * pool_size; ++i) kv[i] = int(random() % 255) - 127;
    for (int i = 0; i < 2 * pool_size / 64; ++i) scales[i] = uint16_t(0x2100 + random() % 1024);
    for (int i = 0; i < 3 * elements; ++i) query[i] = (int(random() % 16384) - 8192) / 5203.f;
    for (int i = 0; i < pages; ++i) table[i] = (i * 73 + 1) % pages;
    table[0] = table[107] = -1;
    constexpr int lengths[] = {cap, 2048, 65, 1, 63, 64, 2049, 385};
    for (int t = 0; t < rows; ++t) {
        const int count = lengths[t];
        k::qsa_step_fill(steps + t * k::kStepCount, (t == 0 ? cells : count) - 1, shape);
        for (int c = 0; c < cap; ++c) ids[t * cap + c] = c + (t == 0 ? 1024 : 0);
        if (t >= 2) std::shuffle(ids + t * cap, ids + t * cap + count, random);
    }
    k::QsaAttnPools pool{};
    pool.page_table = table;
    pool.k_q = kv;
    pool.v_q = kv + pool_size;
    pool.k_scale = scales;
    pool.v_scale = scales + pool_size / 64;
    auto* panel = take.operator()<uint8_t>(k::qwen4_output::code_bytes);
    if (panel) q.memset(panel, 0x58, k::qwen4_output::code_bytes);
    auto run = [&](int n, int limit, const uint8_t* codes = nullptr) {
        return k::qwen4_qsa_gated(query, pool, ids, steps, limit, shape, fused, gate, got, n, &q, codes);
    };
    bool ok = !run(0, cap) && !run(rows, cap - 1);
    const auto* values = pool.v_q;
    pool.v_q = nullptr;
    ok = ok && !run(rows, cap);
    pool.v_q = values;
    for (int n = 1; n <= rows && ok; ++n) {
        const size_t scratch_bytes = (rows * span + 32) * sizeof(float);
        q.memset(original, 0xff, scratch_bytes);
        q.memset(fused, 0xff, scratch_bytes);
        q.memset(ref, 0x5a, bytes + 64);
        q.memset(got, 0x5a, bytes + 64);
        k::qsa_decode_attn_batch(query, pool, ids, steps, cap, shape, original, attn, n, &q);
        k::native_qsa_gate_quantize_q8_1(attn, gate, ref, heads, dim, n, &q);
        const bool launched = run(n, cap);
        q.wait_and_throw();
        ok = launched && !std::memcmp(original, fused, scratch_bytes) && !std::memcmp(ref, got, bytes + 64);
        if (ok && panel) {
            q.memset(fused, 0xff, scratch_bytes);
            q.memset(got, 0x5a, bytes + 64);
            const bool hinted = run(n, cap, panel);
            q.wait_and_throw();
            ok = hinted && !std::memcmp(original, fused, scratch_bytes) && !std::memcmp(ref, got, bytes + 64);
        }
        if (!ok) std::fprintf(stderr, "Qwen4 QSA chunk or gate mismatch at %d rows, stride %zu\n", n, span);
    }
    for (void* p : allocations) sycl::free(p, q);
    return ok;
}
#endif
#endif

// Exercise a partial workgroup and more than one head/token. Check the FP16
// scale and input sum as well as all 32 signed codes against the two launches.
static bool check_gated_q8(sycl::queue& q, int heads, int dim, int tokens) {
    const size_t elements = size_t(heads) * dim * tokens;
    const size_t bytes = k::native_q8_1_bytes(heads * dim, tokens);
    auto* input = sycl::malloc_shared<float>(elements, q);
    auto* gate = sycl::malloc_shared<float>(2 * elements, q);
    auto* temp = sycl::malloc_device<float>(elements, q);
    auto* expected = sycl::malloc_shared<uint8_t>(bytes, q);
    auto* actual = sycl::malloc_shared<uint8_t>(bytes, q);
    for (size_t i = 0; i < elements; ++i) {
        input[i] = i < 32 ? 0.f : float(int(i * 6599 % 8191) - 4095) * 0.01f;
        gate[2 * i] = float(int(i % 29) - 14) * 0.25f;
        gate[2 * i + 1] = float(int(i % 71) - 35) * 0.125f;
    }
    k::native_qsa_gate_apply(input, gate, temp, heads * tokens, dim, &q);
    k::native_quantize_q8_1(temp, expected, heads * dim, tokens, &q);
    k::native_qsa_gate_quantize_q8_1(input, gate, actual, heads, dim, tokens, &q);
    q.wait_and_throw();
    const bool same = std::memcmp(actual, expected, bytes) == 0;
    if (!same) std::fprintf(stderr, "QSA gated Q8_1 mismatch at heads=%d width=%d rows=%d\n", heads, dim, tokens);
    sycl::free(actual, q);
    sycl::free(expected, q);
    sycl::free(temp, q);
    sycl::free(gate, q);
    sycl::free(input, q);
#ifdef STRATA_Q4_LITE
    return same;
}

// Compare the complete FP32 output and Q8_1 blocks with the independent
// two-launch path. Include zero blocks and guards after the active rows.
static bool check_gdn_wave2(sycl::queue& q) {
    if (!strata::kqp_b70::enabled(q.get_device()) || !k::b70_wave2_enabled()) return true;
    constexpr int size = 128, heads = 32, columns = size * heads, rows = 8;
    constexpr int fields = 2 * columns, values = rows * columns + 32, bytes = values / 32 * 36;
    std::mt19937 rng(537);
    std::vector<void*> memory;
    auto input = [&](int n, float scale) {
        std::vector<float> host(n);
        for (auto& x : host) x = (int(rng() % 8192) - 4096) * scale;
        auto* p = sycl::malloc_device<float>(n, q);
        memory.push_back(p);
        q.memcpy(p, host.data(), host.size() * sizeof(float)).wait_and_throw();
        return p;
    };
    auto* state = input(columns * size, 0.00004f);
    auto* h = input(rows * fields, 0.00002f);
    auto* z = input(rows * columns, 0.00025f);
    auto* gate = input(rows * heads, 0.00010f);
    auto* beta = input(rows * heads, 0.00005f);
    auto* gamma = input(size, 0.00020f);
    auto* output = sycl::malloc_device<float>(values, q);
    auto* image = sycl::malloc_device<uint8_t>(bytes, q);
    auto* panel = sycl::malloc_device<uint8_t>(4096 * 2048, q);
    q.memset(panel, 0, 4096 * 2048);
    q.memset(gamma, 0, 32 * sizeof(float));
    std::vector<uint8_t> ref(bytes + values * sizeof(float)), got(ref.size());
    constexpr int states = heads * size * size;
    auto* temp = input(states, 0.f);
    auto* keep = sycl::malloc_device<int>(1, q);
    std::vector<float> before(states), after(states);
    auto run = [&](int n, bool fused, std::vector<uint8_t>& buffer) {
        q.memset(output, 0x97, values * sizeof(float));
        q.memset(image, 0x13, bytes);
        if (n == 1) q.memcpy(temp, state, states * sizeof(float));
        if (!fused && n == 1) {
            q.fill(keep, 1, 1);
            k::gdn_step_norm_multi(temp, h, fields, gate, beta, z, gamma, 1.e-6f, output, 16, heads, 1, keep, &q);
        } else if (!k::gdn_try_qwen4_norm(n == 1 ? temp : state, h, fields, gate, beta, z, gamma, 1.e-6f,
                                          output, 16, heads, n, &q, fused ? image : nullptr, panel, fused, n == 1))
            return false;
        if (n == 1) q.memcpy(fused ? after.data() : before.data(), temp, states * sizeof(float));
        if (!fused && !k::b70_esimd_quantize_q8_1(output, image, columns * n, &q)) return false;
        q.memcpy(buffer.data(), image, bytes);
        q.memcpy(buffer.data() + bytes, output, values * sizeof(float)).wait_and_throw();
        return true;
    };
    bool same = true;
    for (int n = 1; n <= rows; ++n) {
        if (!run(n, false, ref) || !run(n, true, got) || ref != got ||
            (n == 1 && std::memcmp(before.data(), after.data(), states * sizeof(float)))) {
            std::fprintf(stderr, "GDN Wave-2 image or normalized values differ at width %d\n", n);
            same = false;
            break;
        }
    }
    // Compare a chain of partial and full accepts, including exact fills,
    // overflow, one-row commits and a drain before the next request.
    auto* history = sycl::malloc_device<k::GdnDeferredHead>(heads, q);
    auto* previous = sycl::malloc_device<int>(1, q);
    auto* qkv = input(rows * fields, 0.0002f);
    auto* filters = input(fields * 4, 0.0002f);
    auto* conv = input(fields * 3, 0.0002f);
    for (bool fused_conv : {false, true}) {
        q.memcpy(temp, state, states * sizeof(float));
        int live = 0;
        // A one-row step leaves no queued deltas but still has to restore
        // the session layout. Drain an exact fill separately from an overflow.
        struct Step { int n, kept; bool drain = false; };
        for (auto [n, take, drain] : {Step{8, 2}, {6, 6}, {3, 2}, {1, 1, true}, {8, 8, true},
                                      {7, 4}, {5, 1}, {2, 2}, {4, 3, true}}) {
            if (!live) k::gdn_qwen4_begin(temp, states, 1, &q);
            if (fused_conv) k::gdn_conv_l2_multi(conv, qkv, filters, h, fields, heads, 1.e-6f, n, &q, 0, false);
            auto step = [&](float* st, k::GdnDeferredHead* records, std::vector<uint8_t>& buffer) {
                q.memset(output, 0x97, values * sizeof(float));
                q.memset(image, 0x13, bytes);
                k::Qwen4GdnConv local{};
                if (fused_conv && records && n > 1) local = {conv, qkv, filters};
                // Only the reference can see the normalized convolution rows.
                // Accidentally reading the old buffer must fail this comparison.
                const auto* input_h = local.qkv ? qkv : h;
                if (!k::gdn_try_qwen4_norm(st, input_h, fields, gate, beta, z, gamma, 1.e-6f, output, 16, heads, n,
                                            &q, image, panel, true, n == 1, records, previous, false, local))
                    return false;
                q.memcpy(buffer.data(), image, bytes);
                q.memcpy(buffer.data() + bytes, output, values * sizeof(float)).wait_and_throw();
                return true;
            };
            q.fill(previous, live, 1);
            if (!step(state, nullptr, ref) || !step(temp, history, got) || ref != got) {
                std::fprintf(stderr, "GDN replay mismatch at width %d after %d accepted rows, fused conv %d\n", n, live, fused_conv);
                same = false;
                break;
            }
            if (n == 1) {
                live = 0;
            } else {
                q.fill(keep, take, 1);
                k::gdn_commit_state_multi(state, h, fields, gate, beta, 16, heads, n, keep, &q);
                live = (live + n > rows ? 0 : live) + take;
            }
            if (drain) {
                k::gdn_qwen4_finish(temp, states, history, 1, live, &q);
                q.memcpy(before.data(), state, states * sizeof(float));
                q.memcpy(after.data(), temp, states * sizeof(float)).wait_and_throw();
                if (std::memcmp(before.data(), after.data(), states * sizeof(float))) {
                    std::fprintf(stderr, "GDN state differs after draining %d rows\n", live);
                    same = false;
                    break;
                }
                live = 0;
            }
        }
        if (!same) break;
    }
    // Plain decode uses the same layout but commits every row without
    // history. Check the first step, repeated steps, and a session read.
    q.memcpy(temp, state, states * sizeof(float));
    k::gdn_qwen4_begin(temp, states, 1, &q);
    for (int i = 0; i < rows && same; ++i) {
        auto single = [&](float* st, bool tiled, std::vector<uint8_t>& buffer) {
            if (!k::gdn_try_qwen4_norm(st, h + i * fields, fields, gate + i * heads, beta + i * heads,
                                       z + i * columns, gamma, 1.e-6f, output, 16, heads, 1, &q, image,
                                       panel, true, true, nullptr, nullptr, tiled)) return false;
            q.memcpy(buffer.data(), image, columns / 32 * 36);
            q.memcpy(buffer.data() + bytes, output, columns * sizeof(float)).wait_and_throw();
            return true;
        };
        if (!single(state, false, ref) || !single(temp, true, got) ||
            std::memcmp(ref.data(), got.data(), columns / 32 * 36) ||
            std::memcmp(ref.data() + bytes, got.data() + bytes, columns * sizeof(float))) {
            std::fprintf(stderr, "GDN tiled single-row output differs at step %d\n", i);
            same = false;
        }
    }
    k::gdn_qwen4_finish(temp, states, nullptr, 1, 0, &q);
    q.memcpy(before.data(), state, states * sizeof(float));
    q.memcpy(after.data(), temp, states * sizeof(float)).wait_and_throw();
    if (std::memcmp(before.data(), after.data(), states * sizeof(float))) {
        std::fprintf(stderr, "GDN tiled single-row state differs after a session read\n");
        same = false;
    }
    sycl::free(previous, q);
    sycl::free(history, q);

    // Uniform Q, K and V give every lane the same normalized value. A
    // zero gate input z halves gamma. Exercise both signs of the Q8 ties
    // and the adjacent floats in both halves of each 32-element block.
    q.fill(state, 0.f, states);
    q.fill(h, 1.f, rows * fields);
    q.fill(gate, -128.f, rows * heads);
    q.fill(beta, 1.f, rows * heads);
    q.fill(z, 0.f, rows * columns);
    float ties[size]{};
    for (int j = 0; j < size; j += 16) {
        ties[j] = 254.f;
        for (int i = 0; i < 5; ++i) {
            const float v = (i % 2 ? -1.f : 1.f) * float(2 * (j / 16 * 5 + i) + 1);
            ties[j + 3 * i + 1] = std::nextafter(v, 0.f);
            ties[j + 3 * i + 2] = v;
            ties[j + 3 * i + 3] = std::nextafter(v, v * 2.f);
        }
    }
    q.memcpy(gamma, ties, sizeof(ties));
    for (int n : {1, 4, 8}) {
        if (!run(n, false, ref) || !run(n, true, got) || ref != got) {
            std::fprintf(stderr, "GDN Wave-2 half-step mismatch at width %d\n", n);
            same = false;
        }
    }

    q.wait_and_throw();
    for (auto* p : memory) sycl::free(p, q);
    sycl::free(keep, q);
    sycl::free(panel, q);
    sycl::free(image, q);
    sycl::free(output, q);
#endif
    return same;
}

// The 2,048-channel Qwen4 residual fits below the ESIMD dispatch
// threshold as a single row. Every row of a verify window must still
// produce the same 32 codes, scale and FP16 block sum as that row alone.
static bool check_qwen4_quant_rows(sycl::queue& q) {
    constexpr int width = 2048, rows = 8;
    const size_t stride = k::native_q8_1_bytes(width, 1);
    auto* input = sycl::malloc_shared<float>(width * rows, q);
    auto* single = sycl::malloc_shared<uint8_t>(rows * stride, q);
    auto* batch = sycl::malloc_shared<uint8_t>(rows * stride, q);
    std::mt19937 gen(418);
    std::uniform_real_distribution<float> samples(-3.f, 3.f);
    size_t different[3]{};
    for (int n = 2; n <= rows; ++n) {
        for (int i = 0; i < width * n; ++i) input[i] = samples(gen);
        // Cancellation across the last two pairs distinguishes their order.
        std::fill_n(input, 32, 0.f);
        input[0] = 64.f;
        input[1] = 0x1p-19f;
        input[2] = -64.f;
        // Include the last float below a tie as well as the exact tie.
        std::fill_n(input + 32, 32, 0.f);
        input[32] = 127.f;
        input[33] = std::nextafter(0.5f, 0.f);
        input[34] = -input[33];
        input[35] = 0.5f;
        input[36] = -0.5f;
        // Verify both divisions on values at and adjacent to half steps.
        for (int b = 64; b < width; b += 32) {
            input[b] = float(gen() % 65535 + 1) / 3777.f;
            const float d = input[b] / 127.f;
            for (int j = 1; j < 32; ++j) {
                const float x = d * (float(int(gen() % 253) - 126) - 0.5f);
                input[b + j] = j % 3 == 1 ? std::nextafter(x, 0.f) :
                             j % 3 == 2 ? std::nextafter(x, 1e9f) : x;
            }
        }
        for (int t = 0; t < n; ++t)
            k::native_quantize_q8_1(input + t * width, single + t * stride, width, 1, &q);
        k::native_quantize_q8_1(input, batch, width, n, &q);
        q.wait_and_throw();
        for (size_t i = 0; i < n * stride; ++i)
            if (batch[i] != single[i]) ++different[i % 36 < 2 ? 0 : (i % 36 < 4 ? 1 : 2)];
    }
    sycl::free(batch, q);
    sycl::free(single, q);
    sycl::free(input, q);
    if (!different[0] && !different[1] && !different[2]) return true;
    std::fprintf(stderr, "Q8_1 verify vs single mismatch (bytes): scales=%zu sums=%zu codes=%zu\n",
                 different[0], different[1], different[2]);
    return false;
}

#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
static bool check_draft_history(sycl::queue& q) {
    if (!strata::kqp_b70::enabled(q.get_device())) return true;
    constexpr int keys = 2064, ring = keys * 2 * 128, tile = 8 * 2 * 128, qn = 8 * 16 * 128;
    constexpr int scales = qn / 32, part = k::kDf2PartChunks * 16 * 8 * 130;
    auto* query = sycl::aligned_alloc_shared<float>(64, qn + tile * 2, q);
    auto* kv = sycl::aligned_alloc_shared<uint16_t>(64, ring * 2, q);
    auto* meta = sycl::malloc_shared<int32_t>(2, q);
    auto* tag = sycl::malloc_shared<int64_t>(keys, q);
    auto* x = sycl::malloc_shared<int8_t>(qn * 2, q);
    auto* scratch = sycl::malloc_shared<float>(part * 2 + 2 * scales, q);
    if (!query || !kv || !meta || !tag || !x || !scratch) return false;
    auto* scale = scratch + 2 * part;
    std::mt19937 random(514);
    for (int i = 0; i < qn + 2 * tile; ++i) query[i] = (int(random() % 4097) - 2048) / 1024.f;
    for (int i = 0; i < 2 * ring; ++i) kv[i] = uint16_t((random() & 0x8000u) | (0x3c00u + random() % 1024));
    bool same = true;
    // Untagged rings keep the exact FP32 path. For tagged rings compare
    // the merged attention output. The new tiles are in physical order.
    for (bool tagged : {false, true}) {
        for (int pos : {0, 3, 31, 54, 64, 128, 2047, 2048, 2063, 2064, 4110, 32768}) {
            meta[0] = pos;
            meta[1] = 17;
            std::fill_n(tag, keys, -1);
            for (int i = std::max(0, pos - keys); i < pos; ++i)
                tag[i % keys] = (int64_t(meta[1] - (i % 31 == 2)) << 32) | i;
            for (int a = 0; a < 2; ++a) {
                k::df2_attention_variant(a == 0 ? 2 : 0);
                k::df2_attention_bf16(query, kv, kv + ring, query + qn, query + qn + tile, meta, keys, 2048, 16, 2,
                                      scratch + a * part, x + a * qn, scale + a * scales, &q, tagged ? tag : nullptr, meta + 1, true,
                                      k::kDf2PartChunks);
            }
            q.wait_and_throw();
            if (tagged) {
                double err = 0., norm = 0.;
                for (int slot = 0; slot < 128; ++slot) {
                    double out[2][128]{};
                    for (int m = 0; m < 2; ++m) {
                        // The reference groups four heads across eight tokens.
                        // The tiled kernel stores [token, head] and appends
                        // (peak, sum) pairs after all 8 x 16 value panels.
                        const int row = (slot / 4 % 8) * 16 + (slot / 32) * 4 + slot % 4;
                        auto partial = [&](int c) { return scratch + m * part + c * 128 * 130; };
                        const int stats = m ? 128 * 128 + row * 2 : slot * 130;
                        float peak = -INFINITY;
                        for (int c = 0; c < k::kDf2PartChunks; ++c) peak = std::max(peak, partial(c)[stats]);
                        double den = 0.;
                        for (int c = 0; c < k::kDf2PartChunks; ++c) {
                            const float* p = partial(c);
                            const double weight = std::exp(double(p[stats]) - peak);
                            den += p[stats + 1] * weight;
                            for (int i = 0; i < 128; ++i) {
                                const int panel = (row / 8) * 8 + i / 16;
                                const int index = m ? (panel * 8 + row % 8) * 16 + i % 16 : stats + 2 + i;
                                out[m][i] += p[index] * weight;
                            }
                        }
                        for (auto& v : out[m]) v /= den;
                    }
                    for (int i = 0; i < 128; ++i) {
                        const double diff = out[0][i] - out[1][i];
                        norm += out[0][i] * out[0][i];
                        err += diff * diff;
                    }
                }
                // Include the quantized input actually passed to the next layer.
                int delta = 0;
                for (int j = 0; j < qn; ++j) delta = std::max(delta, std::abs(int(x[j]) - x[qn + j]));
                const double rel = std::sqrt(err / norm);
                if (!(rel <= 0.0001) || delta > 1) {
                    std::fprintf(stderr, "draft history at %d: relative L2 %.9g, max Q8 delta %d\n", pos, rel, delta);
                    same = false;
                }
                continue;
            }
            size_t different = 0;
            for (int j = 0; j < part; ++j) different += scratch[j] != scratch[j + part];
            const bool exact = !std::memcmp(x, x + qn, qn) && !std::memcmp(scale, scale + scales, scales * sizeof(float));
            if (!exact || different) std::fprintf(stderr, "draft history at %d: %zu partials differ, output equal %d\n",
                                                 pos, different, int(exact));
            same &= !different && exact;
        }
    }
    sycl::free(scratch, q); sycl::free(tag, q); sycl::free(x, q);
    sycl::free(kv, q); sycl::free(query, q); sycl::free(meta, q);
    std::fprintf(stderr, "Qwen4 DFlash 2 BF16 ring with gaps and wrap %s\n", same ? "PASS" : "FAIL");
    return same;
}

namespace strata::kernels {
void b60_mtp_q8_multi_soa_probe(const void*, const void*, float*, int, int, int, void*);
}

// Compare the resident multi-token tile against the scalar row loads in
// the same kernel, including a deliberately misaligned fallback.
static bool check_q8_soa(sycl::queue& q, int inner, int rows) {
    constexpr int columns = 8;
    const size_t bytes = k::native_q8_1_bytes(inner, columns);
    std::vector<uint8_t> image(k::native_mmvq_weight_bytes(8, inner, rows));
    std::mt19937 rng(631);
    for (auto& b : image) b = uint8_t(rng());
    for (size_t i = 0; i < image.size(); i += 544) {
        for (int j = 0; j < 16; ++j) {
            const uint16_t scale = uint16_t(0x2000u + rng() % 0x1400u) | (rng() & 0x8000u);
            std::memcpy(image.data() + i + 2 * j, &scale, 2);
        }
    }
    auto* w = sycl::malloc_device<uint8_t>(image.size(), q);
    auto* x = sycl::malloc_shared<float>(inner * columns, q);
    auto* aligned = sycl::aligned_alloc_device<uint8_t>(64, bytes, q);
    auto* other = sycl::aligned_alloc_device<uint8_t>(64, bytes + 4, q);
    auto* out = sycl::malloc_device<float>(rows * columns + 16, q);
    for (int i = 0; i < columns * inner; ++i) x[i] = i < 32 ? 0.f : float(int(rng() % 4096) - 2048) / 128;
    q.memcpy(w, image.data(), image.size());
    k::native_quantize_q8_1(x, aligned, inner, columns, &q);
    q.memcpy(other + 4, aligned, bytes);
    bool same = true;
    std::vector<float> ref(rows * columns + 16), got(ref.size());
    // Reconstruct an ordinary GGUF input for the in-place dense cache.
    std::vector<uint8_t> raw(image.size());
    for (size_t i = 0; i < raw.size() / 34; ++i) {
        const size_t blocks = inner / 32, row = i / blocks;
        const size_t tile = (row / 16 * blocks + i % blocks) * 544;
        std::memcpy(raw.data() + i * 34, image.data() + tile + row % 16 * 2, 2);
        for (size_t j = 0; j < 8; ++j)
            std::memcpy(raw.data() + i * 34 + 2 + j * 4, image.data() + tile + 32 + j * 64 + row % 16 * 4, 4);
    }
    auto* dense = sycl::malloc_device<uint8_t>(raw.size(), q);
    q.memcpy(dense, raw.data(), raw.size()).wait_and_throw();
    // The prompt path may start inside a tile and may use a padded stride.
    constexpr int count = 19;
    const int ld = inner + 8;
    const size_t plane = size_t(count) * ld;
    auto* decoded = sycl::malloc_device<uint16_t>(5 * plane, q);
    auto decode = [&](std::vector<uint16_t>& dest) {
        q.memset(decoded, 0xa5, 5 * plane * sizeof(uint16_t));
        k::dequant_bf16(8, dense, 13, count, inner, decoded, &q);
        k::dequant_f16(8, dense, 13, count, inner, decoded + plane, &q);
        if (!k::dequant_f16_ld(8, dense, 13, count, inner, ld, decoded + 2 * plane, &q)) same = false;
        k::dequant_f32(8, dense, 13, count, inner, reinterpret_cast<float*>(decoded + 3 * plane), &q);
        q.memcpy(dest.data(), decoded, dest.size() * sizeof(uint16_t)).wait_and_throw();
    };
    std::vector<uint16_t> raw_output(5 * plane), plane_output(5 * plane);
    decode(raw_output);
    k::b60_register_dense_q8_candidate(dense, rows, inner, int(dpct::get_device_id(q.get_device())));
#ifdef STRATA_Q4S_BMG_AOT
    uint8_t* kv = nullptr;
    if (inner == 2048 && rows == 8192 && strata::qwen4_bmg::qsa()) {
        const size_t part = raw.size() / 16;
        kv = sycl::malloc_device<uint8_t>(part * 2, q);
        q.memcpy(kv, raw.data(), 2 * part);
        for (int i = 0; i < 2; ++i)
            k::b60_register_dense_q8_candidate(kv + i * part, 512, inner, int(dpct::get_device_id(q.get_device())));
    }
#endif
    k::b60_build_dense_q8_caches(true);
    size_t offset = 0;
    if (!k::b60_has_mtp_q8_cache(dense, &offset) || offset != size_t(inner) * rows) same = false;
    decode(plane_output);
    if (raw_output != plane_output) {
        std::fprintf(stderr, "Q8 planar prompt unpack mismatch %d x %d\n", inner, rows);
        same = false;
    }
    for (int n = 1; n <= columns; ++n) {
        q.fill(out, 17.f, ref.size());
        k::b60_mtp_q8_multi_soa_probe(w, aligned, out, inner, rows, n, &q);
        q.memcpy(ref.data(), out, ref.size() * sizeof(float));
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
        if (inner == 4096 && rows == 2048) {
            q.fill(out, 17.f, got.size());
            const auto* plane = reinterpret_cast<const float*>(w);
            k::qwen4_project_to_hc(dense, aligned, out, n, {plane, plane + 65536, plane + 73728}, &q);
            q.memcpy(got.data(), out, got.size() * sizeof(float)).wait_and_throw();
            if (std::memcmp(ref.data(), got.data(), got.size() * sizeof(float))) {
                std::fprintf(stderr, "Q8 output mismatch before HC, tokens %d\n", n);
                same = false;
            }
        }
#endif
#endif
        for (const void* input : {aligned, other + 4}) {
            q.fill(out, 17.f, got.size());
            k::native_q8_0_mmvq(dense, input, out, inner, rows, n, &q);
            q.memcpy(got.data(), out, got.size() * sizeof(float)).wait_and_throw();
            if (std::memcmp(ref.data(), got.data(), got.size() * sizeof(float))) {
                std::fprintf(stderr, "Q8 planar decode mismatch %d x %d, tokens %d\n", inner, rows, n);
                same = false;
            }
        }
    }
#ifdef STRATA_Q4S_BMG_AOT
    if (kv) {
        constexpr int pitch = columns * 512;
        // A bad query stride for K/V must fail the guard check, not overrun the test allocation.
        const size_t capacity = 2 * pitch + columns * 8192;
        auto* kv_out = sycl::malloc_device<float>(capacity, q);
        std::vector<float> a(capacity), b(a.size());
        auto* v = kv + raw.size() / 16;
        const bool indexed = strata::kqp_b70::enabled(q.get_device()) && strata::qwen4_bmg::resident();
        constexpr int kh = columns * 128 + 16, elements = kh + columns * 512 + 16;
        std::vector<uint16_t> index_matrix(640 * inner);
        for (auto& value : index_matrix) value = uint16_t((rng() & 0x8000u) | (0x3980u + rng() % 0x400u));
        auto* index_w = sycl::malloc_device<uint16_t>(index_matrix.size(), q);
        auto* index_out = sycl::malloc_device<float>(elements, q);
        q.memcpy(index_w, index_matrix.data(), index_matrix.size() * sizeof(uint16_t));
        const k::Qwen4IndexPair index{x, index_w, index_w + 128 * inner, index_out, index_out + kh};
        std::vector<float> unjoined(elements), joined(elements);
        for (int n = 1; n <= columns; ++n) {
            q.fill(out, 17.f, ref.size());
            q.fill(kv_out, 17.f, a.size());
            k::native_q8_0_mmvq(dense, aligned, out, inner, rows, n, &q);
            k::native_q8_0_mmvq(kv, aligned, kv_out, inner, 512, n, &q);
            k::native_q8_0_mmvq(v, aligned, kv_out + pitch, inner, 512, n, &q);
            q.memcpy(ref.data(), out, ref.size() * sizeof(float));
            q.memcpy(a.data(), kv_out, a.size() * sizeof(float));
            q.fill(out, 17.f, ref.size());
            q.fill(kv_out, 17.f, a.size());
            if (!k::qwen4_q8_qkv(dense, kv, v, aligned, out, kv_out, kv_out + pitch, n, &q)) same = false;
            q.memcpy(got.data(), out, got.size() * sizeof(float));
            q.memcpy(b.data(), kv_out, b.size() * sizeof(float)).wait_and_throw();
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) ||
                std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float))) {
                auto mismatches = [&](const auto& expected, const auto& actual, int start, int length) {
                    int errors = 0;
                    for (int i = start; i < start + length; ++i) {
                        if (!std::memcmp(&expected[i], &actual[i], sizeof(float))) continue;
                        if (!errors++) std::fprintf(stderr, "index %d, %a instead of %a\n", i, actual[i], expected[i]);
                    }
                    return errors;
                };
                std::fprintf(stderr, "Q8 combined QKV mismatch, tokens %d, Q %d K %d V %d\n", n,
                             mismatches(ref, got, 0, ref.size()), mismatches(a, b, 0, pitch), mismatches(a, b, pitch, capacity - pitch));
                same = false;
            }
            if (indexed) {
                q.fill(index_out, 17.f, elements);
                if (!k::qwen4_indexer_pair(x, index.key, index.query, index.k, index.q, n, &q)) same = false;
                q.memcpy(unjoined.data(), index_out, elements * sizeof(float));
                q.fill(index_out, 17.f, elements);
                q.fill(out, 17.f, ref.size());
                q.fill(kv_out, 17.f, a.size());
                if (!k::qwen4_q8_qkv(dense, kv, v, aligned, out, kv_out, kv_out + pitch, n, &q, &index)) same = false;
                q.memcpy(got.data(), out, ref.size() * sizeof(float));
                q.memcpy(b.data(), kv_out, a.size() * sizeof(float));
                q.memcpy(joined.data(), index_out, elements * sizeof(float)).wait_and_throw();
                if (std::memcmp(unjoined.data(), joined.data(), elements * sizeof(float)) ||
                    std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) ||
                    std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float))) {
                    std::fprintf(stderr, "Q8 QKV with BF16 indexer mismatch for %d rows\n", n);
                    same = false;
                }
            }
        }
        q.wait_and_throw();
        sycl::free(index_out, q);
        sycl::free(index_w, q);
        if (k::qwen4_q8_qkv(dense, kv, v, other + 4, out, kv_out, kv_out + pitch, 3, &q)) same = false;
        std::fprintf(stderr, "Q8 combined QKV checked for 1-8 rows and unaligned input\n");
        sycl::free(kv_out, q);
        sycl::free(kv, q);
    }
#endif
    k::b60_release_dense_q8_caches();
    sycl::free(decoded, q);
    sycl::free(dense, q);
    sycl::free(out, q);
    sycl::free(other, q);
    sycl::free(aligned, q);
    sycl::free(x, q);
    sycl::free(w, q);
    return same;
}

#ifdef STRATA_Q4_LITE
// Compare both projections, the route plan (including untouched words),
// the shared gate and the input of the deferred down projection.
static bool check_shared_route(sycl::queue& q, float* x, uint8_t* xq, const uint8_t* raw, uint8_t* packed,
                               uint8_t* weights, uint8_t* reordered) {
    constexpr int width = 2048, hidden = 512, experts = 256;
    struct Result {
        float logits[8 * experts], gate[8 * hidden], up[8 * hidden], scalar[8];
        alignas(8) int32_t plan[640];
        int32_t ids[64];
        float weights[64];
        uint32_t error;
        alignas(8) uint8_t image[8 * (hidden / 32) * 36];
    };
    auto* results = sycl::malloc_shared<Result>(2, q);
    auto* matrix = sycl::malloc_shared<uint16_t>((experts + 1) * width, q);
    auto* scalar = matrix + experts * width;
    auto* slots = sycl::malloc_shared<int32_t>(experts, q);
    auto* cache = sycl::malloc_device<uint8_t>(64 * experts, q);
    auto* offsets = sycl::malloc_shared<unsigned long long>(experts, q);
    uint64_t table[experts];
    std::mt19937 rng(1927);
    for (int i = 0; i < (experts + 1) * width; ++i)
        matrix[i] = uint16_t((rng() & 0x8000u) | (0x3980u + rng() % 0x400u));
    for (int i = 0; i < experts; ++i) slots[i] = (i * 91 + 17) % experts;
    const size_t bytes = k::native_mmvq_weight_bytes(8, width, hidden);
    for (int i = 0; i < 3; ++i) {
        const int in = i == 2 ? hidden : width, out = i == 2 ? width : hidden;
        k::native_q8_0_pack_host(raw + i * bytes, packed + i * bytes, in, out);
        k::native_q8_0_packed_register(weights + i * bytes, reordered + i * bytes, in, out);
    }
    q.memcpy(reordered, packed, 3 * bytes).wait_and_throw();
    bool equal = true;
    for (int scenario = 0; scenario < 5; ++scenario) {
        if (scenario == 2) {
            // Every rank in the same lane sees the same value.
            for (int i = 32; i < experts; i += 32)
                std::copy_n(matrix, 32 * width, matrix + i * width);
        }
        if (scenario >= 3) std::fill_n(matrix, width * experts, uint16_t(0));
        if (scenario == 3) {
            // With a nonzero first input, seven experts beat the tie at
            // rank eight. Changing its sign switches the winning lane.
            for (int i = 1; i <= 7; ++i) {
                matrix[(32 * i) * width] = uint16_t(0x3f80 + 8 * i);
                matrix[(32 * i + 31) * width] = uint16_t(0xbf80 + 8 * i);
            }
        }
        for (int i = 0; i < experts; ++i)
            offsets[i] = table[i] = i * 64 - (scenario && i == experts - 1 ? 16 : 0);
        const bool direct = strata::qwen4_bmg::uniform_slots(table, experts, 64);
        if (direct != (scenario == 0)) equal = false;
        for (int n = 1; n <= 8; ++n) {
            std::memset(results, 0xa5, 2 * sizeof(Result));
            auto& a = results[0];
            auto& b = results[1];
            a.error = b.error = 0;
            k::Qwen4SharedDown old_down{}, down{};
            k::Qwen4RoutePlan ref{slots, cache, offsets, 64, a.plan, 64, &a.error};
            k::Qwen4RoutePlan plan{slots, cache, direct ? nullptr : offsets, 64, b.plan, 64, &b.error};
            k::Qwen4SharedRoute route{matrix, b.logits, b.ids, b.weights};
            k::bf16_gemv_fp32_mmvf_multi(x, width, matrix, a.logits, experts, width, experts, n, &q);
            if (n == 1) k::native_router_plan_one(a.logits, a.ids, a.weights, ref, &q);
            else k::native_router_plan_many(a.logits, a.ids, a.weights, n, ref, &q);
            const bool old_ok = k::qwen4_shared_prepare(x, xq, scalar, weights, weights + bytes, weights + 2 * bytes,
                                                        a.gate, a.up, a.image, a.scalar, n, old_down, &q);
            const bool ok = k::qwen4_route_shared_prepare(route, plan, x, xq, scalar, weights, weights + bytes, weights + 2 * bytes,
                                                          b.gate, b.up, b.image, b.scalar, n, down, &q);
            q.wait_and_throw();
            if (!old_ok || !ok || a.error || std::memcmp(&a, &b, sizeof(Result)) ||
                down.codes != old_down.codes || down.scales != old_down.scales ||
                down.activation != b.image || down.scalar != b.scalar) {
                std::fprintf(stderr, "Router and shared expert mismatch at width %d, scenario %d\n", n, scenario);
                equal = false;
            }
        }
    }
    for (int i = 0; i < 3; ++i) k::native_q8_0_packed_unregister(weights + i * bytes);
    sycl::free(results, q);
    sycl::free(matrix, q);
    sycl::free(slots, q);
    sycl::free(offsets, q);
    sycl::free(cache, q);
    return equal;
}

#endif
struct WindowBuffers {
    sycl::queue& q;
    std::vector<void*> storage;

    template <class T = float> T* take(size_t n) {
        auto* p = sycl::aligned_alloc_shared<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        storage.push_back(p);
        return p;
    }
    ~WindowBuffers() {
        q.wait();
        for (auto* p : storage) sycl::free(p, q);
    }
};

static bool check_qsa_prepare(sycl::queue& q) {
    constexpr int tokens = 8, cells = 32, pool = 2 * cells * 256, index = 4 * 128;
    WindowBuffers b{q, {}};
    auto* qg = b.take(tokens * 8192);
    auto* input = b.take(tokens * index);
    auto* kv = b.take(tokens * 1024);
    auto* rotated = b.take(tokens * 512);
    auto* gamma = b.take(256 + 256 + 128);
    auto* tail = b.take(3 * 128);
    auto* slots = b.take<int32_t>(tokens * k::kStepCount);
    auto* pos = b.take<int32_t>(tokens * 16);
    auto* table = b.take<int32_t>(cells / 4);
    std::mt19937 rng(5473);
    auto fill = [&](float* p, int n) {
        for (int j = 0; j < n; ++j) p[j] = float(int(rng() % 65537) - 32768) / 8192.f;
    };
    fill(qg, tokens * 8192);
    fill(input, tokens * index);
    fill(kv, tokens * 1024);
    fill(gamma, 640);
    fill(tail, 384);
    for (int i = 0; i < cells / 4; ++i) table[i] = i == 2 ? -1 : (5 * i + 3) % 8;
    for (int i = 0; i < 16 * tokens; ++i) pos[i] = 4092 + i / 16;
    const auto shape = k::qsa_real_shapes();
    const k::RopeScaling rope{};
    constexpr float eps = 1e-6f;
    constexpr size_t floats = tokens * (4096 + index) + 384;
    constexpr size_t bytes = 2 * pool + 2 * pool / 64 * sizeof(uint16_t);
    auto* ref = b.take(floats);
    auto* got = b.take(floats);
    auto* a = b.take<int8_t>(bytes);
    auto* c = b.take<int8_t>(bytes);
    constexpr int dim = 128, blocks = cells / 4 + 1;
    auto* raw = b.take(tokens * dim);
    auto* prefix = b.take(blocks * dim);
    auto* dead = b.take(dim);
    fill(raw, tokens * dim);
    fill(prefix, blocks * dim);
    fill(dead, dim);
    for (int n = 1; n <= tokens; ++n) {
        const int step = n % 2 ? 1 : k::kStepCount;
        for (int t = 0; t < n; ++t) slots[t * step] = (t * 5 + 3) % cells;
        for (auto* p : {ref, got}) {
            std::memset(p, 0x69, floats * sizeof(float));
            std::memcpy(p, input, tokens * index * sizeof(float));
        }
        for (auto* p : {a, c}) std::memset(p, 0x69, bytes);
        auto* as = reinterpret_cast<uint16_t*>(a + 2 * pool);
        auto* cs = reinterpret_cast<uint16_t*>(c + 2 * pool);
        auto* v = kv + tokens * 512;
        k::native_qsa_rms_norm_rope(kv, 256, gamma + 256, rotated, 2 * n, 256, 64, eps, rope, pos, &q);
        k::kv_append_q8_steps(a, a + pool, as, as + pool / 64, table, slots, step, rotated, v, 512, n, shape, &q,
                              nullptr);
        k::native_qsa_rms_norm_rope(qg, 512, gamma, ref + tokens * index, 16 * n, 256, 64, eps, rope, pos, &q);
        k::native_qsa_rms_norm_rope(ref, 128, gamma + 512, ref, 4 * n, 128, 64, eps, rope, pos, &q);
        q.memcpy(ref + floats - 384, tail, 384 * sizeof(float));
        const k::qwen4_stage::Rows rows{qg, kv, v, got + tokens * index, got, gamma, gamma + 256, gamma + 512,
                                        pos, pos, pos, slots, step, table, c, c + pool, cs, cs + pool / 64,
                                        tail, got + floats - 384};
        k::qwen4_stage::prepare(&q, n, rows, rope, eps);
        q.wait_and_throw();
        if (std::memcmp(ref, got, floats * sizeof(float)) || std::memcmp(a, c, bytes)) {
            std::fprintf(stderr, "QSA preparation mismatch with %d rows\n", n);
            return false;
        }

        WindowBuffers scratch{q, {}};
        // Check the whole mutable index, including unused tail slots, the
        // initial spare and the pre-append snapshot used for rollback.
        constexpr int entries = (cells / 4 + 1) * dim, words = 4 * dim + entries;
        auto* serial = scratch.take(words);
        auto* linear = scratch.take(words);
        auto* last = scratch.take<int32_t>(2);
        for (int start : {0, 1, 2, 3, 4, 7, cells - n}) {
            for (int t = 0; t < n; ++t) slots[t * step] = start + t;
            for (auto* p : {serial, linear}) {
                std::copy_n(tail, 3 * dim, p);
                std::copy_n(dead, dim, p + 3 * dim);
                std::copy_n(prefix, entries, p + 4 * dim);
            }
            last[0] = last[1] = -1;
            // The linear kernel converts normal scales with half round-to-even.
            // Compare every K/V code and scale, including untouched pages.
            for (auto* p : {a, c}) std::memset(p, 0x69, bytes);
            k::kv_append_q8_steps(a, a + pool, as, as + pool / 64, table, slots, step, rotated, v, 512, n, shape, &q,
                                  nullptr);
            std::copy_n(input, tokens * index, got);
            std::memset(got + floats - 384, 0x69, 384 * sizeof(float));
            k::QsaIndexerBuffers prior{serial, serial + 3 * dim, serial + 4 * dim, last};
            k::native_qsa_indexer_append_steps(raw, slots, step, n, 0, gamma + 512, eps, prior, shape, cells, rope, &q);
            auto current = rows;
            current.before = linear;
            k::qwen4_stage::Linear state{raw, gamma + 512, linear, linear + 3 * dim, linear + 4 * dim, last + 1, cells};
            k::qwen4_stage::prepare(&q, n, current, rope, eps, state);
            q.wait_and_throw();
            if (std::memcmp(a, c, bytes)) {
                std::fprintf(stderr, "QSA linear KV mismatch at position %d with %d rows\n", start, n);
                return false;
            }
            if (std::memcmp(serial, linear, words * sizeof(float)) || last[0] != last[1] ||
                std::memcmp(tail, current.snapshot, 384 * sizeof(float))) {
                std::fprintf(stderr, "QSA linear index mismatch at position %d with %d rows\n", start, n);
                return false;
            }
        }
    }
    return true;
}


static bool check_indexer_pair(sycl::queue& q, const float* x) {
    WindowBuffers b{q, {}};
    constexpr int w = 2048, kp = 128, qp = 512, kt = kp * 8 + 16, qt = qp * 8 + 16;
    auto* matrix = b.take<uint16_t>((kp + qp) * w);
    auto* got = b.take(kt + qt);
    auto* ref = b.take(kt + qt);
    std::mt19937 rng(14881);
    for (int j = 0; j < (kp + qp) * w; ++j)
        matrix[j] = uint16_t((rng() & 0x8000u) | (0x3980u + rng() % 0x400u));
    for (int n = 1; n <= 8; ++n) {
        for (auto* p : {got, ref}) std::memset(p, 0xa5, (kt + qt) * sizeof(float));
        k::bf16_gemv_fp32_mmvf_multi(x, w, matrix, ref, kp, w, kp, n, &q);
        k::bf16_gemv_fp32_mmvf_multi(x, w, matrix + kp * w, ref + kt, qp, w, qp, n, &q);
        if (!k::qwen4_indexer_pair(x, matrix, matrix + kp * w, got, got + kt, n, &q)) return false;
        q.wait_and_throw();
        if (std::memcmp(got, ref, (kt + qt) * sizeof(float))) {
            std::fprintf(stderr, "QSA paired index projection mismatch for %d rows\n", n);
            return false;
        }
    }
    return true;
}

static bool check_ple_window(sycl::queue& q) {
    constexpr int N = 2048, C = 4 * N, T = 8, H = C * 9;
    WindowBuffers b{q, {}};
    std::mt19937 rng(762);
    auto values = [&](int n) {
        auto* p = b.take(n);
        for (int i = 0; i < n; ++i) p[i] = float(int(rng() % 4097) - 2048) / 1024.f;
        return p;
    };
    auto* x = values(N * T);
    auto* r = values(C * T);
    auto* state = values(H);
    auto* gamma = values(3 * C);
    auto* w = b.take<uint16_t>((C + N) * N);
    auto* filter = b.take<uint16_t>(4 * C);
    for (int i = 0; i < (C + N) * N; ++i) w[i] = uint16_t((rng() & 0x8000u) | (0x3900u + rng() % 1024));
    for (int i = 0; i < 4 * C; ++i) filter[i] = uint16_t((rng() & 0x8000u) | (0x3000u + rng() % 2048));
    k::PleWeights p{};
    p.key_bf16 = w;
    p.value_bf16 = w + C * N;
    p.conv1d_f16 = filter;
    p.norm_key = gamma;
    p.norm_query = gamma + C;
    p.norm_conv = gamma + C * 2;
    auto* parent = b.take<int32_t>(T);
    for (int t = 0; t < T; ++t) parent[t] = t ? (t - 1) / 2 : -1;
    auto* scratch = b.take<uint8_t>(k::ple_block_scratch_bytes());
    auto* kref = b.take(C * T);
    auto* vref = b.take(N * T);
    auto* keys = b.take(C * T);
    auto* val = b.take(N * T);
    auto* norm = b.take(C * T);
    constexpr size_t words = C * T + H * (1 + T);
    auto* ref = b.take(words);
    auto* got = b.take(words);
    for (int n = 2; n <= T; ++n) {
        k::bf16_gemv_fp32_mmvf_multi(x, N, p.key_bf16, kref, C, N, C, n, &q);
        k::bf16_gemv_fp32_mmvf_multi(x, N, p.value_bf16, vref, N, N, N, n, &q);
        k::ple_window::project_rows(q, n, x, p, keys, val);
        q.wait_and_throw();
        if (std::memcmp(keys, kref, n * C * 4) || std::memcmp(val, vref, n * N * 4)) {
            std::fprintf(stderr, "PLE projection mismatch with %d rows\n", n);
            return false;
        }
        for (bool tree : {false, true}) {
            std::memcpy(keys, kref, n * C * 4);
            std::memcpy(ref, r, C * T * 4);
            auto* live = ref + C * T;
            auto* snapshots = live + H;
            std::memcpy(live, state, H * 4);
            std::memset(snapshots, 0xa5, H * T * 4);
            std::memcpy(got, ref, words * 4);
            for (int t = 0; t < n; ++t) {
                auto* dst = snapshots + t * H;
                auto* prev = live;
                if (tree) {
                    q.memcpy(dst, t ? snapshots + parent[t] * H : live, H * 4);
                    prev = dst;
                }
                k::PleOut out{};
                out.normalized = norm + t * C;
                out.result = ref + t * C;
                k::ple_block_projected(kref + t * C, vref + t * N, out.result, prev, p, out, scratch, &q);
                k::ple_history_advance(prev, out.normalized, &q);
                if (!tree) q.memcpy(dst, live, H * 4);
            }
            k::ple_window::apply(q, n, keys, val, got, got + C * T, got + C * T + H, tree ? parent : nullptr, p);
            q.wait_and_throw();
            if (std::memcmp(got, ref, words * 4) || std::memcmp(norm, keys, n * C * 4)) {
                auto diffs = [](const float* a, const float* b, int sz) {
                    int cnt = 0;
                    for (int i = 0; i < sz; ++i)
                        if (std::memcmp(a+i, b+i, sizeof(float))) ++cnt;
                    return cnt;
                };
                std::fprintf(stderr, "PLE mismatch at %d rows, tree=%d: residual %d, history %d, norm %d\n",
                             n, int(tree), diffs(got, ref, C*T), diffs(got+C*T, ref+C*T, H*(T+1)), diffs(norm, keys, n*C));
                return false;
            }
        }
    }
    return true;
}
#endif

#else
#ifdef STRATA_Q4_LITE
static bool check_draft_history(sycl::queue& q) {
    if (!strata::kqp_b70::enabled(q.get_device())) return true;
    constexpr int keys = 2064, ring = keys * 2 * 128, tile = 8 * 2 * 128, qn = 8 * 16 * 128;
    constexpr int scales = qn / 32, part = k::kDf2PartChunks * 16 * 8 * 130;
    auto* query = sycl::aligned_alloc_shared<float>(64, qn + tile * 2, q);
    auto* kv = sycl::aligned_alloc_shared<uint16_t>(64, ring * 2, q);
    auto* meta = sycl::malloc_shared<int32_t>(2, q);
    auto* tag = sycl::malloc_shared<int64_t>(keys, q);
    auto* x = sycl::malloc_shared<int8_t>(qn * 2, q);
    auto* scratch = sycl::malloc_shared<float>(part * 2 + 2 * scales, q);
    if (!query || !kv || !meta || !tag || !x || !scratch) return false;
    auto* scale = scratch + 2 * part;
    std::mt19937 random(514);
    for (int i = 0; i < qn + 2 * tile; ++i) query[i] = (int(random() % 4097) - 2048) / 1024.f;
    for (int i = 0; i < 2 * ring; ++i) kv[i] = uint16_t((random() & 0x8000u) | (0x3c00u + random() % 1024));
    bool same = true;
    // Untagged rings keep the exact FP32 path. For tagged rings compare
    // the merged attention output. The new tiles are in physical order.
    for (bool tagged : {false, true}) {
        for (int pos : {0, 3, 31, 54, 64, 128, 2047, 2048, 2063, 2064, 4110, 32768}) {
            meta[0] = pos;
            meta[1] = 17;
            std::fill_n(tag, keys, -1);
            for (int i = std::max(0, pos - keys); i < pos; ++i)
                tag[i % keys] = (int64_t(meta[1] - (i % 31 == 2)) << 32) | i;
            for (int a = 0; a < 2; ++a) {
                k::df2_attention_variant(a == 0 ? 2 : 0);
                k::df2_attention_bf16(query, kv, kv + ring, query + qn, query + qn + tile, meta, keys, 2048, 16, 2,
                                      scratch + a * part, x + a * qn, scale + a * scales, &q, tagged ? tag : nullptr, meta + 1, true,
                                      k::kDf2PartChunks);
            }
            q.wait_and_throw();
            if (tagged) {
                double err = 0., norm = 0.;
                for (int slot = 0; slot < 128; ++slot) {
                    double out[2][128]{};
                    for (int m = 0; m < 2; ++m) {
                        // The reference groups four heads across eight tokens.
                        // The tiled kernel stores [token, head] and appends
                        // (peak, sum) pairs after all 8 x 16 value panels.
                        const int row = (slot / 4 % 8) * 16 + (slot / 32) * 4 + slot % 4;
                        auto partial = [&](int c) { return scratch + m * part + c * 128 * 130; };
                        const int stats = m ? 128 * 128 + row * 2 : slot * 130;
                        float peak = -INFINITY;
                        for (int c = 0; c < k::kDf2PartChunks; ++c) peak = std::max(peak, partial(c)[stats]);
                        double den = 0.;
                        for (int c = 0; c < k::kDf2PartChunks; ++c) {
                            const float* p = partial(c);
                            const double weight = std::exp(double(p[stats]) - peak);
                            den += p[stats + 1] * weight;
                            for (int i = 0; i < 128; ++i) {
                                const int panel = (row / 8) * 8 + i / 16;
                                const int index = m ? (panel * 8 + row % 8) * 16 + i % 16 : stats + 2 + i;
                                out[m][i] += p[index] * weight;
                            }
                        }
                        for (auto& v : out[m]) v /= den;
                    }
                    for (int i = 0; i < 128; ++i) {
                        const double diff = out[0][i] - out[1][i];
                        norm += out[0][i] * out[0][i];
                        err += diff * diff;
                    }
                }
                // Include the quantized input actually passed to the next layer.
                int delta = 0;
                for (int j = 0; j < qn; ++j) delta = std::max(delta, std::abs(int(x[j]) - x[qn + j]));
                const double rel = std::sqrt(err / norm);
                if (!(rel <= 0.0001) || delta > 1) {
                    std::fprintf(stderr, "draft history at %d: relative L2 %.9g, max Q8 delta %d\n", pos, rel, delta);
                    same = false;
                }
                continue;
            }
            size_t different = 0;
            for (int j = 0; j < part; ++j) different += scratch[j] != scratch[j + part];
            const bool exact = !std::memcmp(x, x + qn, qn) && !std::memcmp(scale, scale + scales, scales * sizeof(float));
            if (!exact || different) std::fprintf(stderr, "draft history at %d: %zu partials differ, output equal %d\n",
                                                 pos, different, int(exact));
            same &= !different && exact;
        }
    }
    sycl::free(scratch, q); sycl::free(tag, q); sycl::free(x, q);
    sycl::free(kv, q); sycl::free(query, q); sycl::free(meta, q);
    std::fprintf(stderr, "Qwen4 DFlash 2 BF16 ring with gaps and wrap %s\n", same ? "PASS" : "FAIL");
    return same;
}

#endif
#endif
int main() {
    auto& q = dpct::get_in_order_queue();
    if (!strata::qwen4_bmg::verify(q.get_device())) return 77;
    strata::qwen4_bmg::resident_serving.store(true, std::memory_order_relaxed);

    // An odd output width also exercises the last partially occupied workgroup.
    constexpr int width = 2048, rows = 2049, columns = 8;
    const size_t weight_bytes = k::native_mmvq_weight_bytes(8, width, rows);
    std::vector<uint8_t> gguf(weight_bytes), packed(weight_bytes);
    std::mt19937 random(91);
    for (auto& v : gguf) v = uint8_t(random());
    for (size_t offset = 0; offset < weight_bytes; offset += 34) {
        const uint16_t bits = uint16_t(0x2400u + random() % 0x1000u);
        std::memcpy(gguf.data() + offset, &bits, sizeof(bits));
    }
    // With zero integer dots and negative scales every contribution to row
    // zero is -0. The reference accumulates into +0 before reducing the row.
    for (size_t block = 0; block < size_t(width / 32); ++block) {
        const uint16_t minus_one = 0xbc00;
        std::memcpy(gguf.data() + 34 * block, &minus_one, sizeof(minus_one));
        std::memset(gguf.data() + 34 * block + 2, 0, 32);
    }
    k::native_q8_0_pack_host(gguf.data(), packed.data(), width, rows);
    auto* weights = sycl::malloc_device<uint8_t>(weight_bytes, q);
    auto* reordered = sycl::malloc_device<uint8_t>(weight_bytes, q);
    auto* x = sycl::malloc_device<float>(width * columns, q);
    auto* quantized = sycl::malloc_device<uint8_t>(k::native_q8_1_bytes(width, columns), q);
    auto* out = sycl::malloc_device<float>(rows * columns, q);
    std::vector<float> input(width * columns), expected(rows * columns), actual(rows * columns);
    for (auto& v : input) v = float(int(random() % 2049) - 1024) / 512.f;
    q.memcpy(weights, gguf.data(), weight_bytes);
    q.memcpy(reordered, packed.data(), weight_bytes);
    q.memcpy(x, input.data(), input.size() * sizeof(float));
    k::native_quantize_q8_1(x, quantized, width, columns, &q);
    bool same = check_qwen4_quant_rows(q);
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
    same = check_gdn_wave2(q) && same;
#endif
#ifdef STRATA_Q4_LITE
#if defined(STRATA_XMX_SG16)
    const auto enabled = [](const char* key) {
        const auto* v = std::getenv(key);
        return !v || v[0] == '1';
    };
    if (strata::kqp_b70::enabled(q.get_device()) && strata::qwen4_bmg::qsa() &&
        enabled("STRATA_SYCL_QSA_CHUNK_DOWN") && enabled("STRATA_SYCL_QSA_VALUE8_K8_VEC"))
        same = check_qsa_merge(q) && same;
#endif
#endif
    if (!q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu) && k::b60_mtp_q8_cache_requested()) {
        same = check_q8_soa(q, 4096, 2048) && same;
        same = check_q8_soa(q, 2048, 8192) && same;
    }
#endif
    same = check_gated_q8(q, 3, 32, 1) && same;
    for (int n = 1; n <= 8; ++n) same = check_gated_q8(q, 16, 256, n) && same;
    for (int n = 1; n <= columns; ++n) {
        const size_t count = size_t(rows) * n;
        k::native_q8_0_mmvq(weights, quantized, out, width, rows, n, &q);
        q.memcpy(expected.data(), out, count * sizeof(float)).wait_and_throw();
        k::native_q8_0_packed_register(weights, reordered, width, rows);
        q.fill(out, 0.f, count);
        k::native_q8_0_mmvq(weights, quantized, out, width, rows, n, &q);
        q.memcpy(actual.data(), out, count * sizeof(float)).wait_and_throw();
        k::native_q8_0_packed_unregister(weights);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(expected[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
                std::fprintf(stderr, "Q8_0 packed projection mismatch at width %d, element %zu\n", n, i);
                same = false;
                break;
            }
        }
    }
#ifdef STRATA_Q4_LITE
#if defined(STRATA_XMX_SG16)
    if (strata::kqp_b70::enabled(q.get_device())) {
        same = check_draft_history(q) && same;
#ifdef STRATA_Q4_LITE
        same = check_indexer_pair(q, x) && same;
        same = check_qsa_prepare(q) && same;
        std::fprintf(stderr, "QSA 1-8 row index projections, KV writes and rollback state checked\n");
        const char* sg16 = std::getenv("STRATA_BMG_MMVF_SG16");
        if (sg16 && sg16[0] == '0') {
            if (k::qwen4_ple_window_supported(&q)) return 1;
            std::fprintf(stderr, "Qwen4 PLE window disabled with SG16 off\n");
        } else {
            same = k::qwen4_ple_window_supported(&q) && check_ple_window(q) && same;
            std::fprintf(stderr, "Qwen4 PLE projections, residual, history and rollback checked\n");
        }
#ifdef STRATA_Q4_LITE
        same = check_shared_route(q, x, quantized, gguf.data(), packed.data(), weights, reordered) && same;
        std::fprintf(stderr, "Qwen4 router, shared expert and resident plan compared at widths 1-8 with mixed and tied logits\n");
#endif
#endif
    }
#endif
#endif
    // Two independent matrices use different codes/scales and output buffers.
    // Check K/V (also shared gate/up) and the transposed shared-down shape.
    for (const auto [inner, outer] : {std::pair{2048, 512}, std::pair{512, 2048}}) {
        const size_t bytes = k::native_mmvq_weight_bytes(8, inner, outer);
        auto* second_out = sycl::malloc_device<float>(size_t(outer) * columns, q);
        std::vector<float> second_expected(size_t(outer) * columns);
        for (size_t i = 0; i < 2; ++i)
            k::native_q8_0_pack_host(gguf.data() + i * bytes, packed.data() + i * bytes, inner, outer);
        q.memcpy(reordered, packed.data(), 2 * bytes).wait_and_throw();
        for (int n = 1; n <= columns; ++n) {
            const size_t count = size_t(outer) * n;
            k::native_q8_0_mmvq(weights, quantized, out, inner, outer, n, &q);
            k::native_q8_0_mmvq(weights + bytes, quantized, second_out, inner, outer, n, &q);
            q.memcpy(expected.data(), out, count * sizeof(float));
            q.memcpy(second_expected.data(), second_out, count * sizeof(float)).wait_and_throw();
            for (size_t i = 0; i < 2; ++i)
                k::native_q8_0_packed_register(weights + i * bytes, reordered + i * bytes, inner, outer);
            q.fill(out, 0.0f, count);
            q.fill(second_out, 0.0f, count);
            if (inner == 2048) {
                if (!k::native_q8_0_packed_pair(weights, weights + bytes, quantized, out, second_out,
                                                inner, outer, n, &q)) return 1;
                q.memcpy(actual.data(), second_out, count * sizeof(float)).wait_and_throw();
                if (std::memcmp(second_expected.data(), actual.data(), count * sizeof(float))) {
                    const auto at = std::mismatch(second_expected.begin(), second_expected.begin() + count, actual.begin()).first - second_expected.begin();
                    std::fprintf(stderr, "Second Q8 projection %dx%d rows=%d first=%td ref=%a got=%a\n", inner, outer, n, at,
                        double(second_expected[at < ptrdiff_t(count) ? at : 0]), double(actual[at < ptrdiff_t(count) ? at : 0]));
                    same = false;
                }
            } else {
                k::native_q8_0_mmvq(weights, quantized, out, inner, outer, n, &q);
            }
            q.memcpy(actual.data(), out, count * sizeof(float)).wait_and_throw();
            if (std::memcmp(expected.data(), actual.data(), count * sizeof(float))) {
                const auto at = std::mismatch(expected.begin(), expected.begin() + count, actual.begin()).first - expected.begin();
                std::fprintf(stderr, "First Q8 projection %dx%d rows=%d first=%td ref=%a got=%a\n", inner, outer, n, at,
                    double(expected[at < ptrdiff_t(count) ? at : 0]), double(actual[at < ptrdiff_t(count) ? at : 0]));
                same = false;
            }
            for (size_t i = 0; i < 2; ++i) k::native_q8_0_packed_unregister(weights + i * bytes);
        }
        sycl::free(second_out, q);
    }
    // Compare both fused stages against the three existing kernels plus a
    // separate sigmoid scale. Check the hidden bytes and raw gate as well.
    constexpr int hidden = 512;
    std::vector<uint16_t> gate_weights(width);
    for (auto& v : gate_weights)
        v = uint16_t((random() & 0x8000u) | (0x3980u + random() % 0x400u));
    auto* scalar_weights = sycl::malloc_device<uint16_t>(width, q);
    auto* logits = sycl::malloc_device<float>(columns, q);
    const size_t image_bytes = k::native_q8_1_bytes(hidden, columns);
    auto* image = sycl::malloc_device<uint8_t>(image_bytes, q);
    std::vector<uint8_t> ref_image(image_bytes), got_image(image_bytes);
    std::vector<float> ref_gate(columns), got_gate(columns);
    q.memcpy(scalar_weights, gate_weights.data(), width * sizeof(uint16_t));
    k::native_q8_0_pack_host(gguf.data(), packed.data(), hidden, width);
    q.memcpy(reordered, packed.data(), k::native_mmvq_weight_bytes(8, hidden, width));
    for (int n = 1; n <= columns; ++n) {
        const size_t bytes = k::native_q8_1_bytes(hidden, n), count = size_t(n) * width;
        const float* up = x + columns * hidden;
        k::native_swiglu_quantize_q8_1(x, up, image, hidden, n, &q);
        k::native_q8_0_mmvq(weights, image, out, hidden, width, n, &q);
        k::bf16_gemv_fp32_mmvf_multi(x, width, scalar_weights, logits, 1, width, 1, n, &q);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
            out[i] *= 1.0f / (1.0f + sycl::native::exp(-logits[i / width]));
        });
        q.memcpy(expected.data(), out, count * sizeof(float));
        q.memcpy(ref_gate.data(), logits, n * sizeof(float));
        q.memcpy(ref_image.data(), image, bytes);
        q.fill(out, 0.f, count);
        q.fill(logits, 0.f, n);
        q.fill(image, uint8_t(0), bytes);
        k::native_q8_0_packed_register(weights, reordered, hidden, width);
        if (!k::native_qwen4_shared_down(weights, x, scalar_weights, x, up, image, logits, out, width, hidden, n, &q))
            return 1;
        q.memcpy(actual.data(), out, count * sizeof(float));
        q.memcpy(got_gate.data(), logits, n * sizeof(float));
        q.memcpy(got_image.data(), image, bytes).wait_and_throw();
        k::native_q8_0_packed_unregister(weights);
        if (std::memcmp(expected.data(), actual.data(), count * sizeof(float)) ||
            std::memcmp(ref_gate.data(), got_gate.data(), n * sizeof(float)) ||
            std::memcmp(ref_image.data(), got_image.data(), bytes)) {
            std::fprintf(stderr, "Shared expert projection mismatch at width %d\n", n);
            same = false;
        }
    }
    sycl::free(scalar_weights, q);
    sycl::free(logits, q);
    sycl::free(image, q);
    // One extra output keeps the reference on the generic SIMD32 MMVF.
    constexpr int bf16_ldx = width + 2, bf16_ldy = 520;
    std::vector<uint16_t> bf16_weights(width * 513);
    for (auto& bits : bf16_weights)
        bits = uint16_t((random() & 0x8000u) | (0x3800u + random() % 0x800u));
    std::vector<float> bf16_input(bf16_ldx * columns);
    for (float& value : bf16_input) value = float(int(random() % 2049) - 1024) / 512.f;
    auto* bf16_w = sycl::malloc_device<uint16_t>(bf16_weights.size(), q);
    auto* bf16_x = sycl::malloc_device<float>(bf16_input.size(), q);
    q.memcpy(bf16_w, bf16_weights.data(), bf16_weights.size() * sizeof(uint16_t));
    q.memcpy(bf16_x, bf16_input.data(), bf16_input.size() * sizeof(float));
    for (int n = 1; n <= columns; ++n) {
        const size_t bytes = size_t(n) * bf16_ldy * sizeof(float);
        k::bf16_gemv_fp32_mmvf_multi(bf16_x, bf16_ldx, bf16_w, out, bf16_ldy, width, 513, n, &q);
        q.memcpy(expected.data(), out, bytes);
        for (int height : {128, 256, 512}) {
            k::bf16_gemv_fp32_mmvf_multi(bf16_x, bf16_ldx, bf16_w, out, bf16_ldy, width, height, n, &q);
            q.memcpy(actual.data(), out, bytes).wait_and_throw();
            for (int token = 0; token < n; ++token) {
                const size_t at = size_t(token) * bf16_ldy;
                if (std::memcmp(expected.data() + at, actual.data() + at, height * sizeof(float))) {
                    std::fprintf(stderr, "BF16 projection mismatch at %d outputs and %d tokens\n", height, n);
                    same = false;
                    break;
                }
            }
        }
    }
    sycl::free(bf16_x, q);
#ifndef STRATA_Q4_LITE
    sycl::free(bf16_w, q);
#endif
    // The Q5_K verifier reuses integer input sums across rows. Compare against
    // the original single-column kernel with exactly the same quantized inputs.
    constexpr int q5_rows = 8192;
    std::vector<uint8_t> q5(k::native_mmvq_weight_bytes(13, width, q5_rows));
    for (auto& v : q5) v = uint8_t(random());
    for (size_t offset = 0; offset < q5.size(); offset += 176) {
        const uint16_t scales[] = {uint16_t(0x2400 + random() % 0x1000), uint16_t(0x2000 + random() % 0x1000)};
        std::memcpy(q5.data() + offset, scales, sizeof(scales));
    }
    auto* q5_weights = sycl::malloc_device<uint8_t>(q5.size(), q);
    auto* q5_out = sycl::malloc_device<float>(q5_rows * columns, q);
    q.memcpy(q5_weights, q5.data(), q5.size());
    expected.resize(q5_rows * columns);
    actual.resize(expected.size());
    const size_t stride = k::native_q8_1_bytes(width, 1);
    const size_t scratch_bytes = columns * 4096 * sizeof(float);
    auto* scratch = sycl::malloc_device<uint8_t>(scratch_bytes, q);
    if (k::native_qwen4_prepare_gdn_q5(quantized, scratch, 1, width, 8192, 4096, columns, &q)) return 1;
    for (int height : {4096, 8192}) {
        for (int n = 0; n < columns; ++n)
            k::native_q5_k_mmvq(q5_weights, quantized + n * stride, q5_out + n * height, width, height, 1, &q);
        q.memcpy(expected.data(), q5_out, columns * height * sizeof(float)).wait_and_throw();
        for (int n = 1; n <= columns; ++n) {
            const size_t bytes = size_t(n) * height * sizeof(float);
            k::native_q5_k_mmvq(q5_weights, quantized, q5_out, width, height, n, &q);
            q.memcpy(actual.data(), q5_out, bytes).wait_and_throw();
            if (std::memcmp(expected.data(), actual.data(), bytes)) {
                std::fprintf(stderr, "Q5_K projection mismatch at %d rows and %d columns\n", height, n);
                same = false;
            }
            if (!k::native_qwen4_prepare_gdn_q5(quantized, scratch, scratch_bytes, width, 8192, 4096, n, &q)) return 1;
            q.memset(q5_out, 0xff, bytes);
            k::native_qwen4_gdn_q5_mmvq(q5_weights, scratch, q5_out, height, n, &q);
            q.memcpy(actual.data(), q5_out, bytes).wait_and_throw();
            if (std::memcmp(expected.data(), actual.data(), bytes)) {
                std::fprintf(stderr, "Prepared GDN Q5_K mismatch at %d rows and %d columns\n", height, n);
                same = false;
            }
        }
    }
    constexpr int gate_rows = q5_rows / 2;
    const auto* q5_gate_weights = q5_weights + q5.size() / 2;
    auto* gate_out = sycl::malloc_device<float>(gate_rows * columns, q);
    std::vector<float> expected_gate(gate_rows * columns), actual_gate(expected_gate.size());
    for (int n = 0; n < columns; ++n)
        k::native_q5_k_mmvq(q5_gate_weights, quantized + n * stride, gate_out + n * gate_rows, width, gate_rows, 1, &q);
    q.memcpy(expected_gate.data(), gate_out, expected_gate.size() * sizeof(float)).wait_and_throw();
    // The last single-column reference above contains the full QKV projection.
    for (int n = 1; n <= columns; ++n) {
        const size_t qkv_bytes = size_t(n) * q5_rows * sizeof(float);
        const size_t gate_bytes = size_t(n) * gate_rows * sizeof(float);
        if (!k::native_qwen4_prepare_gdn_q5(quantized, scratch, scratch_bytes, width, q5_rows, gate_rows, n, &q)) return 1;
        q.memset(q5_out, 0xff, qkv_bytes);
        q.memset(gate_out, 0xff, gate_bytes);
        k::native_qwen4_gdn_q5_pair(q5_weights, q5_gate_weights, scratch, q5_out, gate_out, n, &q);
        q.memcpy(actual.data(), q5_out, qkv_bytes);
        q.memcpy(actual_gate.data(), gate_out, gate_bytes).wait_and_throw();
        if (std::memcmp(expected.data(), actual.data(), qkv_bytes) ||
            std::memcmp(expected_gate.data(), actual_gate.data(), gate_bytes)) {
            std::fprintf(stderr, "Paired GDN Q5_K projection mismatch at %d columns\n", n);
            same = false;
        }
    }
#ifdef STRATA_Q4_LITE
    constexpr int heads = 32, plane = heads * columns;
    auto* params = sycl::malloc_shared<float>(2 * heads, q);
    auto* ref_ab = sycl::malloc_shared<float>(2 * plane, q);
    auto* got_ab = sycl::malloc_shared<float>(2 * plane, q);
    for (int i = 0; i < heads; ++i) {
        params[i] = (i % 3 == 0 ? 24.f : (i - 16) * .25f);
        params[i + heads] = -(i + 1) * .0625f;
    }
    k::Qwen4GdnAB ab{x, bf16_w, bf16_w + width * heads, params, params + heads, got_ab, got_ab + plane};
    for (int n = 1; n <= columns; ++n) {
        std::memset(ref_ab, 0xa5, 2 * plane * sizeof(float));
        std::memset(got_ab, 0xa5, 2 * plane * sizeof(float));
        k::gdn_ab_multi(x, ab.alpha, ab.beta, ab.dt, ab.a, ref_ab, ref_ab + plane, width, heads, n, &q);
        if (!k::native_qwen4_prepare_gdn_q5(quantized, scratch, scratch_bytes, width, q5_rows, gate_rows, n, &q)) return 1;
        const size_t qkv_bytes = size_t(n) * q5_rows * sizeof(float);
        const size_t gate_bytes = size_t(n) * gate_rows * sizeof(float);
        q.memset(q5_out, 0xff, qkv_bytes);
        q.memset(gate_out, 0xff, gate_bytes);
        k::native_qwen4_gdn_q5_pair(q5_weights, q5_gate_weights, scratch, q5_out, gate_out, n, &q, ab);
        q.memcpy(actual.data(), q5_out, qkv_bytes);
        q.memcpy(actual_gate.data(), gate_out, gate_bytes).wait_and_throw();
        if (std::memcmp(ref_ab, got_ab, 2 * plane * sizeof(float)) ||
            std::memcmp(expected.data(), actual.data(), qkv_bytes) ||
            std::memcmp(expected_gate.data(), actual_gate.data(), gate_bytes)) {
            std::fprintf(stderr, "GDN Q5_K with decay and update projections differs at %d columns\n", n);
            same = false;
        }
    }
    sycl::free(bf16_w, q);
    sycl::free(params, q);
    sycl::free(ref_ab, q);
    sycl::free(got_ab, q);
#endif
    sycl::free(gate_out, q);
    sycl::free(scratch, q);
    sycl::free(q5_weights, q);
    sycl::free(q5_out, q);
    sycl::free(out, q);
    sycl::free(quantized, q);
    sycl::free(x, q);
    sycl::free(reordered, q);
    sycl::free(weights, q);
    std::fprintf(stderr, "qwen4_packed_projection_parity: %s (1–8 rows, Q8, BF16 and Q5_K)\n", same ? "PASS" : "FAIL");
    return same ? 0 : 1;
}
