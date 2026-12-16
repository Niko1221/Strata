// sycl/src/core/dflash2_head_test.cpp - #5286: the DFlash2 draft head of a Q6_K output head that STRATA_Q6_PLANAR stores as planes.
// A random Q6_K matrix (the output head), converted to planes as native_head.cpp does at load; the draft vocabulary's rows are gathered with
// Dflash2Drafter::gather_draft_head and served with native_q6_k_mmvq, bitwise against the same rows of the whole head's result.  A Q8_0 head (never planar) is
// gathered as rows, byte for byte.  `--legacy` gathers the planar head as GGUF rows, the way dflash2.cpp did before the fix: its draft head is garbage and the
// test must FAIL (registered WILL_FAIL).  Needs one SYCL GPU; no model.
//   dflash2_head_test [--legacy]
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/dflash2.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dflash2_pair.hpp"
#include "strata/kernels/dflash2.hpp"
#include "../qwen4_bmg.hpp"
#include <cmath>
#include "strata/kernels/verify_kernels.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::core::Dflash2Drafter;

static int g_fail = 0;
static void check(bool ok, const char* what) { std::printf("  %-96s %s\n", what, ok ? "ok" : "FAIL"); if (!ok) ++g_fail; }

static void test_wide_draft_head(sycl::queue& queue) {
    using namespace strata::kernels;
    if (kWindowMaxT < kDf2BatchDrafts) return;
    constexpr int k = 2560, n = 513, cols = kDf2BatchDrafts;
    constexpr size_t weight_blocks = (size_t) k * n / 32;
    std::vector<uint8_t> weights(weight_blocks * 34);
    uint32_t rand = 7411;
    for (auto& b : weights) { rand = rand * 1664525u + 1013904223u; b = rand >> 16; }
    for (size_t i = 0; i < weight_blocks; ++i) {
        weights[i * 34] = 0;
        weights[i * 34 + 1] = 0x3c;
    }
    std::vector<float> input(k * cols);
    for (size_t i = 0; i < input.size(); ++i) input[i] = (float)((i * 7919) % 1013) / 512.f - 1.f;
    auto* dw = sycl::malloc_device<uint8_t>(weights.size(), queue);
    auto* dx = sycl::malloc_device<float>(input.size(), queue);
    auto* xq = sycl::malloc_device<uint8_t>(native_q8_1_bytes(k, cols), queue);
    auto* dy = sycl::malloc_device<float>(n * cols, queue);
    queue.memcpy(dw, weights.data(), weights.size());
    queue.memcpy(dx, input.data(), input.size() * sizeof(float));
    native_quantize_q8_1(dx, xq, k, cols, &queue);
    for (int width = 9; width <= cols; ++width) {
        std::vector<float> reference(n * width), result(n * width);
        native_mmvq(8, dw, xq, dy, k, n, width, &queue);
        queue.memcpy(reference.data(), dy, reference.size() * sizeof(float)).wait_and_throw();
        df2_batch_head_mmvq(8, dw, xq, dy, k, n, width, &queue);
        queue.memcpy(result.data(), dy, result.size() * sizeof(float)).wait_and_throw();
        check(std::memcmp(result.data(), reference.data(), result.size() * sizeof(float)) == 0,
              "wide Q8_0 draft logits match the two ordinary head launches bitwise");
    }
    sycl::free(dy, queue);
    sycl::free(xq, queue);
    sycl::free(dx, queue);
    sycl::free(dw, queue);
}

// Compare packed projections with the active SIMD16 pair kernel, including
// the distinct 8-column and tiled launches and unused rows in the output.
static void test_qwen4_q4_panels(sycl::queue& q) {
#if defined(STRATA_XMX_SG16)
    using namespace strata::kernels;
    if (!strata::qwen4_bmg::verify(q.get_device())) return;
    if (const auto* mode = std::getenv("STRATA_DF2_GEMM4"); mode && std::atoi(mode)) return;
    unsigned seed = 781039u;
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    constexpr int rows[] = {32, 48, 16}, width = 128, capacity = (32 + 48 + 16) * width + 16;
    for (int k : {2048, 6144, 10240}) {
        const int nb = k / 32, elements = width * k;
        const size_t bytes = size_t(32 + 48 + 16) * nb * 18;
        std::vector<uint8_t> blocks(bytes), codes(elements);
        for (auto& c : blocks) c = next() >> 24;
        for (size_t j = 0; j < bytes; j += 18) blocks[j + 1] = (blocks[j + 1] & 0x8f) | 0x20;
        for (auto& c : codes) c = next() >> 24;
        std::vector<float> scales(elements / 32);
        for (auto& d : scales) d = float(next() >> 8) * 0x1p-28f;
        auto alloc = [&](size_t size) { return static_cast<uint8_t*>(sycl::aligned_alloc_device(64, size, q)); };
        auto* raw = alloc(bytes);
        auto* tiled = alloc(bytes);
        auto* packed = alloc(bytes);
        auto* xq = alloc(elements);
        auto* xd = reinterpret_cast<float*>(alloc(scales.size() * sizeof(float)));
        auto* out = reinterpret_cast<float*>(alloc(capacity * sizeof(float)));
        q.memcpy(raw, blocks.data(), bytes);
        q.memcpy(xq, codes.data(), elements);
        q.memcpy(xd, scales.data(), scales.size() * sizeof(float));
        Df2Mat mat[3];
        const void* panels[3];
        int row = 0;
        for (int i = 0; i < 3; ++i) {
            const size_t off = size_t(row) * nb * 18;
            df2_q4_tile(raw + off, tiled + off, tiled + off + rows[i] * (k / 2), k, rows[i] * nb, &q);
            df2_q4_panel(tiled + off, packed + off, k, rows[i], &q);
            panels[i] = packed + off;
            mat[i] = {tiled + off, out + row * width, rows[i], true};
            row += rows[i];
        }
        std::vector<float> ref(capacity), got(capacity);
        for (int cols : {4, 5, 6, 7, 8, 9, 15, 16, 17, 126, 128}) {
            const int n = cols <= 8 ? 3 : cols <= 17 ? 2 : 1;
            const auto size = capacity * sizeof(float);
            q.memset(out, 0xa5, size);
            df2_gemm(mat, n, xq, xd, k, cols, &q);
            q.memcpy(ref.data(), out, size).wait_and_throw();
            q.memset(out, 0xa5, size);
            const bool used = df2_q4_panel_gemm(mat, panels, n, xq, xd, k, cols, &q);
            q.memcpy(got.data(), out, size).wait_and_throw();
            check(used && !std::memcmp(got.data(), ref.data(), size), "Qwen4 Q4_0 panels match the pair kernel and guards");
        }
        check(!df2_q4_panel_gemm(mat, panels, 1, xq, xd, k, 3, &q) &&
              !df2_q4_panel_gemm(mat, panels, 2, xq, xd, k, 129, &q) &&
              !df2_q4_panel_gemm(mat, panels, 1, xq + 16, xd, k, 8, &q),
              "Qwen4 Q4_0 unsupported sizes and misaligned activations fall back");
        sycl::free(raw, q);
        sycl::free(tiled, q);
        sycl::free(packed, q);
        sycl::free(xq, q);
        sycl::free(xd, q);
        sycl::free(out, q);
    }
#endif
}

// Zero query and key vectors make every valid key equally likely. Only
// the first context tile has non-zero values. The causal window drops one
// of these keys for each new draft row and admits one more block value.
static void test_qwen4_mlp_quant(sycl::queue& q) {
    using namespace strata::kernels;
    if (!strata::qwen4_bmg::is_battlemage(q.get_device())) {
        std::puts("  SKIP Qwen4 MLP quantization requires Battlemage");
        return;
    }
    constexpr int rows = 8, width = 2048, hidden = 6144, elems = rows * hidden;
    constexpr size_t panel = size_t(width) * hidden / 32 * 18;
    constexpr size_t bytes = elems + elems / 32 * sizeof(float) + 128;
    auto* panels = sycl::aligned_alloc_device<uint8_t>(64, 2 * panel, q);
    auto* inputs = sycl::malloc_device<float>(2 * elems, q);
    auto* out = sycl::aligned_alloc_device<uint8_t>(64, bytes, q);
    if (panels && inputs && out) {
        std::vector<float> host(2 * elems);
        for (size_t i = 0; i < host.size(); ++i)
            host[i] = i % 97 ? (int((i * 6113) % 4093) - 2046) / 1024.f : 0.f;
        q.memset(panels, 0x5a, 2 * panel);
        q.memcpy(inputs, host.data(), host.size() * sizeof(float));
        auto* aux = inputs + elems;
        auto* scales = reinterpret_cast<float*>(out + elems + 64);
        auto capture = [&](bool swiglu, bool hint) {
            q.memset(out, 0xa5, bytes);
            if (swiglu) {
                if (hint) df2_mlp_swiglu_quant(inputs, aux, panels, out, scales, &q);
                else df2_swiglu_quant(inputs, aux, rows, hidden, out, scales, &q);
            } else {
                const auto* base = aux + rows * 512;
                if (hint) df2_mlp_conv_quant(inputs, aux, base, panels, panels + panel, out, scales, &q);
                else df2_conv_quant(inputs, aux, 512, base, rows, width, 16, out, scales, &q);
            }
            std::vector<uint8_t> image(bytes);
            q.memcpy(image.data(), out, bytes).wait_and_throw();
            return image;
        };
        check(capture(false, false) == capture(false, true), "Qwen4 MLP convolution preserves codes, scales and padding");
        check(capture(true, false) == capture(true, true), "Qwen4 MLP SwiGLU preserves codes, scales and padding");
    } else {
        check(false, "Qwen4 MLP quantization buffers allocated");
    }
    if (out) sycl::free(out, q);
    if (inputs) sycl::free(inputs, q);
    if (panels) sycl::free(panels, q);
}

static void test_qwen4_history(sycl::queue& q) {
    using namespace strata::kernels;
    using strata::qwen4_bmg::resident_serving;
    if (!strata::qwen4_bmg::verify(q.get_device()) || !df2_short_block_supported()) return;
    if (std::getenv("STRATA_DF2_ATTN_CHUNK")) return;
    constexpr int rows = 8, ring = 2064, width = 2048, kv = 2, hd = 128, heads = 16;
    const bool previous = resident_serving.exchange(true);
    auto* x = sycl::malloc_device<float>(rows * width, q);
    auto* ring_k = sycl::malloc_device<float>(ring * kv * hd, q);
    auto* ring_v = sycl::malloc_device<float>(ring * kv * hd, q);
    auto* anchor = sycl::malloc_device<int32_t>(1, q);
    auto* part = sycl::malloc_device<float>(kDf2PartChunks * (heads / 4) * 32 * 130, q);
    auto* codes = sycl::malloc_device<int8_t>(rows * width, q);
    auto* scale = sycl::malloc_device<float>(rows * width / 32, q);
    q.fill(x, 0.f, rows * width);
    q.fill(ring_k, 0.f, ring * kv * hd);
    std::vector<float> scales(rows * width / 32);
    std::vector<int8_t> values(rows * width);
    bool correct = true;
    for (int pos : {2047, 2048, 2310, 4096}) {
        q.fill(anchor, int32_t(pos), 1);
        q.parallel_for(sycl::range<1>(ring * kv * hd), [=](sycl::id<1> i) {
            const int slot = i[0] / hd % ring;
            ring_v[i] = (slot + 2 * ring - (pos - 255)) % ring < 64 ? 1.f : 0.f;
        });
        for (bool history : {false, true}) {
            if (history)
                df2_qwen4_history(x, ring_k, ring_v, x, x, anchor, ring, part, codes, scale, &q, nullptr, nullptr);
            else
                df2_attention(x, ring_k, ring_v, x, x, anchor, ring, 256, heads, kv, part, codes, scale, &q,
                              nullptr, nullptr, true);
            q.memcpy(scales.data(), scale, scales.size() * sizeof(float));
            q.memcpy(values.data(), codes, values.size()).wait_and_throw();
            const int factor = history && pos >= 2048 ? 8 : 1;
            for (int j = 0; j < rows * width; ++j) {
                const int live = 64 - j / width;
                const float expected = float(live * factor) / (256 + live * (factor - 1));
                correct &= values[j] == 127 && std::fabs(scales[j / 32] * 127 - expected) < 2e-6f;
            }
        }
    }
    check(correct, "Qwen4 short history keeps causal masking, context wrap and the 2048-position threshold");
    // Compare the full payload, including masked chunks, with the
    // ordinary attention path. Only the oldest chunk's peak can change.
    constexpr int chunk_words = rows * heads * (hd + 2), words = 5 * chunk_words;
    std::vector<float> expected(words), actual(words);
    auto* tags = sycl::malloc_device<int64_t>(ring, q);
    auto* epoch = sycl::malloc_device<int32_t>(1, q);
    q.fill(epoch, int32_t(7), 1);
    q.parallel_for(sycl::range<1>(ring * kv * hd), [=](sycl::id<1> i) {
        uint32_t seed = uint32_t(i[0]) * 1664525u + 1013904223u;
        auto sample = [&]() {
            seed = (seed ^ (seed >> 16)) * 0x96bbca6bu;
            return float(int(seed >> 8) - 8388608) / 8388608.f;
        };
        ring_k[i] = sample();
        ring_v[i] = sample();
        if (i[0] < rows * width) x[i] = sample();
    });
    bool match = true;
    for (int pos : {0, 1, 255, 256, 2047, 2048, 2161, 4350, 32768}) {
        q.fill(anchor, int32_t(pos), 1);
        q.parallel_for(sycl::range<1>(ring), [=](sycl::id<1> item) {
            const int i = item[0], p = pos - 1 - i;
            const int slot = (p + ring) % ring;
            // Use a stale epoch for a full tile and isolated positions.
            const int64_t version = (i >= 63 && i < 127) || (i % 11 == 0) ? 6 : 7;
            tags[slot] = p >= 0 ? ((version << 32) | p) : -1;
        });
        df2_attention(x, ring_k, ring_v, x, x, anchor, ring, 256, heads, kv, part, codes, scale, &q, tags, epoch, true);
        q.memcpy(expected.data(), part, words * sizeof(float)).wait_and_throw();
        q.memset(part, 0xab, words * sizeof(float));
        df2_qwen4_history(x, ring_k, ring_v, x, x, anchor, ring, part, codes, scale, &q, tags, epoch);
        q.memcpy(actual.data(), part, words * sizeof(float)).wait_and_throw();
        if (pos >= 2048)
            for (int j = 0; j < chunk_words; j += hd + 2) expected[j] += 2.07944154f;
        match &= std::memcmp(expected.data(), actual.data(), words * sizeof(float)) == 0;
    }
    check(match, "Qwen4 history partials match attention with missing, stale and wrapped keys");
    sycl::free(tags, q);
    sycl::free(epoch, q);
    for (void* p : std::vector<void*>{x, ring_k, ring_v, anchor, part, codes, scale}) sycl::free(p, q);
    resident_serving.store(previous);
}

static void test_qwen4_heads(sycl::queue& q) {
    using namespace strata::kernels;
    using strata::qwen4_bmg::resident_serving;
    if (!strata::qwen4_bmg::verify(q.get_device())) return;
    const bool previous = resident_serving.load();
    constexpr int K = 2048, N = 4099, T = 8;
    std::vector<uint8_t> weight(N * (K / 256) * 210);
    uint32_t seed = 51937;
    for (auto& w : weight) w = (seed = seed * 1664525u + 1013904223u) >> 23;
    for (size_t i = 0; i < weight.size(); i += 210) weight[i + 209] = 0x22;
    auto* raw = sycl::malloc_device<uint8_t>(weight.size(), q);
    q.memcpy(raw, weight.data(), weight.size()).wait_and_throw();
    void* w = native_q6_k_planar_adopt(raw, K, N, "Qwen4 test head");
    check(native_q6_k_is_planar(w), "Qwen4 test head is planar");
    std::vector<float> activation(T * K), reference(T * N), got(T * N);
    for (auto& x : activation) x = float((seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.f - 1.f;
    auto* x = sycl::malloc_device<float>(activation.size(), q);
    auto* xq = sycl::malloc_device<uint8_t>(T * (K / 32) * 36, q);
    auto* out = sycl::malloc_device<float>(got.size(), q);
    q.memcpy(x, activation.data(), activation.size() * sizeof(float));
    native_quantize_q8_1(x, xq, K, T, &q);
    for (int t = 4; t <= T; ++t) {
        const size_t bytes = t * N * sizeof(float);
        resident_serving.store(false);
        native_q6_k_mmvq(w, xq, out, K, N, t, &q);
        q.memcpy(reference.data(), out, bytes).wait_and_throw();
        resident_serving.store(true);
        q.memset(out, 0xa5, bytes);
        native_q6_k_mmvq(w, xq, out, K, N, t, &q);
        q.memcpy(got.data(), out, bytes).wait_and_throw();
        check(std::memcmp(reference.data(), got.data(), bytes) == 0, "resident planar Q6_K matches ordinary logits");
    }
    native_q6_k_unpack(w);
    sycl::free(w, q);
    sycl::free(x, q);
    sycl::free(xq, q);
    sycl::free(out, q);

    // Compare the whole top-k result, including ties across subgroups
    // and tiles, sparse finite logits, signed zero and vocabulary mapping.
    constexpr int rows = 7, max_n = 131072;
    struct Candidates {
        float values[rows * kDf2TopK];
        int32_t tokens[rows * kDf2TopK];
    } result[2];
    std::vector<float> logits(max_n * rows);
    std::vector<int32_t> map(max_n);
    for (int i = 0; i < max_n; ++i) map[i] = max_n - i;
    auto* input = sycl::malloc_device<float>(logits.size(), q);
    auto* vocab = sycl::malloc_device<int32_t>(max_n, q);
    auto* scratch = sycl::malloc_device<uint32_t>(2 * rows * kDf2TopK * kDf2TopBlocks, q);
    auto* candidates = sycl::malloc_device<Candidates>(1, q);
    q.memcpy(vocab, map.data(), sizeof(int32_t) * max_n);
    for (int n : {32768, 98337, max_n}) {
        for (int i = 0; i < n; ++i) {
            logits[i] = float((seed = seed * 1664525u + 1013904223u) >> 8);
            logits[n + i] = float(i % 37);
            logits[2 * n + i] = i % 2 ? -0.f : 0.f;
            logits[3 * n + i] = -INFINITY;
            logits[4 * n + i] = i == n - 1 ? INFINITY : NAN;
            logits[5 * n + i] = i % 777 == 0 ? -1.f : -INFINITY;
            logits[6 * n + i] = float(i);
        }
        q.memcpy(input, logits.data(), rows * n * sizeof(float));
        for (bool mapped : {false, true}) {
            for (int mode = 0; mode <= 1; ++mode) {
                resident_serving.store(mode != 0);
                q.memset(candidates, mode ? 0xa5 : 0x5a, sizeof(Candidates));
                df2_topk(input, n, mapped ? vocab : nullptr, rows, scratch, candidates->values, candidates->tokens, &q);
                q.memcpy(&result[mode], candidates, sizeof(Candidates)).wait_and_throw();
            }
            check(std::memcmp(&result[0], &result[1], sizeof(Candidates)) == 0, "resident DFlash2 scores and token IDs match");
        }
    }
    resident_serving.store(previous);
    sycl::free(input, q);
    sycl::free(vocab, q);
    sycl::free(scratch, q);
    sycl::free(candidates, q);
}

int main(int argc, char** argv) {
    const bool legacy = argc > 1 && std::strcmp(argv[1], "--legacy") == 0;
    sycl::queue* s = &dpct::get_in_order_queue();
    std::printf("device: %s%s\n", s->get_device().get_info<sycl::info::device::name>().c_str(), legacy ? " (legacy: GGUF-row gather of the planar head)" : "");
    const int n_in = 2560, n_out = 4096, ncols = 3, nsel = 1500;
    const size_t row_bytes = (size_t) (n_in / 256) * 210, wbytes = row_bytes * n_out;
    std::vector<uint8_t> hw(wbytes);
    uint32_t rs = 12345;
    for (auto& b : hw) b = (uint8_t) (rs = rs * 1664525u + 1013904223u, rs >> 13);
    for (size_t b = 0; b < wbytes / 210; ++b) { hw[b * 210 + 208] = 0x00; hw[b * 210 + 209] = 0x3c; }   // d = 1.0 (finite)
    std::vector<float> hx((size_t) ncols * n_in);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = (float) ((i * 7919) % 1000) / 500.f - 1.f;
    float* x = sycl::malloc_device<float>(hx.size(), *s);
    void* xq = sycl::malloc_device((size_t) ncols * (n_in / 32) * 36, *s);
    s->memcpy(x, hx.data(), hx.size() * 4).wait();
    strata::kernels::native_quantize_q8_1(x, xq, n_in, ncols, s);

    std::vector<int32_t> rows(nsel);
    for (int i = 0; i < nsel; ++i) rows[(size_t) i] = (int32_t) (((uint64_t) i * 2654435761ull + 777) % (uint64_t) n_out);
    int32_t* rd = sycl::malloc_device<int32_t>(nsel, *s);
    s->memcpy(rd, rows.data(), nsel * 4).wait();

    // the whole head, GGUF layout: the reference result
    void* w0 = sycl::malloc_device(wbytes, *s);
    s->memcpy(w0, hw.data(), wbytes).wait();
    float* y0 = sycl::malloc_device<float>((size_t) ncols * n_out, *s);
    strata::kernels::native_q6_k_mmvq(w0, xq, y0, n_in, n_out, ncols, s);
    s->wait();
    std::vector<float> ref((size_t) ncols * n_out);
    s->memcpy(ref.data(), y0, ref.size() * 4).wait();

    // the head as planes (what native_head.cpp keeps when STRATA_Q6_PLANAR is on)
    void* wp = sycl::malloc_device(wbytes, *s);
    s->memcpy(wp, hw.data(), wbytes).wait();
    wp = strata::kernels::native_q6_k_planar_adopt(wp, n_in, n_out, "test head");
    if (!strata::kernels::native_q6_k_is_planar(wp)) { std::printf("the head was not made planar (STRATA_Q6_PLANAR=0?): skipped\n"); return 77; }

    std::string err;
    uint8_t* dh = nullptr;
    if (legacy) {   // dflash2.cpp before #5286
        dh = sycl::malloc_device<uint8_t>((size_t) nsel * row_bytes, *s);
        strata::kernels::gather_rows((const uint8_t*) wp, (int64_t) row_bytes, rd, nsel, dh, s);
        s->wait();
    } else {
        dh = Dflash2Drafter::gather_draft_head(wp, 14, (int64_t) row_bytes, rd, nsel, s, err);
        check(dh != nullptr, "the planar head's draft rows are gathered");
        if (dh == nullptr) { std::printf("  %s\n", err.c_str()); return 1; }
        check(strata::kernels::native_q6_k_is_planar(dh), "the draft head is a planar matrix (the registry knows it)");
    }
    float* y1 = sycl::malloc_device<float>((size_t) ncols * nsel, *s);
    strata::kernels::native_q6_k_mmvq(dh, xq, y1, n_in, nsel, ncols, s);
    s->wait();
    std::vector<float> got((size_t) ncols * nsel);
    s->memcpy(got.data(), y1, got.size() * 4).wait();
    size_t bad = 0;
    for (int c = 0; c < ncols; ++c)
        for (int i = 0; i < nsel; ++i)
            if (std::memcmp(&got[(size_t) c * nsel + i], &ref[(size_t) c * n_out + (size_t) rows[(size_t) i]], 4) != 0) ++bad;
    std::printf("  draft logits of %d rows x %d columns against the whole head's: %zu of %zu differ\n", nsel, ncols, bad, got.size());
    check(bad == 0, "the draft head's logits are bitwise the whole head's rows");
    if (!legacy) {
        test_wide_draft_head(*s);
        strata::kernels::native_q6_k_unpack(dh);
        check(!strata::kernels::native_q6_k_is_planar(dh), "native_q6_k_unpack takes the draft head out of the planar registry");
        sycl::free(dh, *s);

        // a head that is not planar (Q8_0, 34 bytes per 32 values): gathered as rows, byte for byte
        const size_t rb8 = (size_t) (n_in / 32) * 34;
        std::vector<uint8_t> h8(rb8 * n_out);
        for (auto& b : h8) b = (uint8_t) (rs = rs * 1664525u + 1013904223u, rs >> 11);
        uint8_t* w8 = sycl::malloc_device<uint8_t>(h8.size(), *s);
        s->memcpy(w8, h8.data(), h8.size()).wait();
        uint8_t* d8 = Dflash2Drafter::gather_draft_head(w8, 8, (int64_t) rb8, rd, nsel, s, err);
        check(d8 != nullptr, "a Q8_0 head's draft rows are gathered");
        if (d8 != nullptr) {
            std::vector<uint8_t> g8((size_t) nsel * rb8);
            s->memcpy(g8.data(), d8, g8.size()).wait();
            size_t bad8 = 0;
            for (int i = 0; i < nsel; ++i)
                if (std::memcmp(&g8[(size_t) i * rb8], &h8[(size_t) rows[(size_t) i] * rb8], rb8) != 0) ++bad8;
            check(bad8 == 0, "the Q8_0 draft rows are the head's rows, byte for byte");
            sycl::free(d8, *s);
        }
    }
    if (!legacy) {
        test_qwen4_heads(*s);
        test_qwen4_q4_panels(*s);
        test_qwen4_mlp_quant(*s);
        test_qwen4_history(*s);
    }
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
