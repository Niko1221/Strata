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
#include "strata/kernels/verify_kernels.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dflash2_prompt.hpp"
#include "../qwen4_bmg.hpp"
#include <cstdlib>
#include <cmath>
#endif

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using strata::core::Dflash2Drafter;

static int g_fail = 0;
static void check(bool ok, const char* what) { std::printf("  %-96s %s\n", what, ok ? "ok" : "FAIL"); if (!ok) ++g_fail; }
#ifdef STRATA_Q4_LITE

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

// Compare every projection, ring cell and epoch tag against the five
// separate writes, including an append that wraps the physical ring.
static void test_qwen4_history(sycl::queue& q) {
#if defined(STRATA_XMX_SG16)
    using namespace strata::kernels;
    if (!strata::qwen4_bmg::verify(q.get_device())) return;
    constexpr int layers = 5, k = 2048, width = 256, rows = 8, slots = 13;
    constexpr size_t bytes = width * (k / 32) * 18;
    struct State {
        float keys[layers][rows * width], values[layers][rows * width];
        uint16_t kring[layers][slots * width], vring[layers][slots * width];
        int64_t tag[slots];
    };
    struct Input {
        int8_t codes[rows * k];
        float scales[rows * (k / 32)], norm[layers][128], rope[rows * 128];
        int32_t pos[rows], epoch;
    };
    auto* raw = sycl::aligned_alloc_shared<uint8_t>(64, 2 * layers * bytes, q);
    auto* panels = sycl::aligned_alloc_device<uint8_t>(64, 2 * layers * bytes, q);
    auto* in = sycl::aligned_alloc_shared<Input>(64, 1, q);
    auto* ref = sycl::malloc_shared<State>(1, q);
    auto* got = sycl::malloc_shared<State>(1, q);
    auto* desc = sycl::malloc_shared<Df2KvLayerDesc>(layers, q);
    if (!raw || !panels || !in || !ref || !got || !desc) throw std::bad_alloc();
    unsigned seed = 739;
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    for (auto& x : in->codes) x = int8_t(next() >> 24);
    for (float& x : in->scales) x = float(next() >> 8) * 0x1p-29f;
    for (float& x : in->rope) x = float(next() >> 8) * 0x1p-23f - 1.f;
    for (int i = 0; i < rows; ++i) in->pos[i] = 2 * slots - 3 + i;
    in->epoch = 17;
    for (int i = 0; i < 2 * layers; ++i) {
        auto* m = raw + i * bytes;
        for (size_t j = 0; j < width * k / 2; ++j) m[j] = next() >> 24;
        auto* scales = reinterpret_cast<sycl::half*>(m + width * k / 2);
        for (size_t j = 0; j < width * (k / 32); ++j) scales[j] = float(next() >> 8) * 0x1p-30f;
        df2_q4_panel(m, panels + i * bytes, k, width, &q);
    }
    q.wait_and_throw();
    for (int i = 0; i < layers; ++i) {
        auto* K = panels + 2 * i * bytes;
        auto* V = K + bytes;
        for (float& x : in->norm[i]) x = float(next() >> 8) * 0x1p-22f;
        desc[i] = {K, K + width * k / 2, V, V + width * k / 2, in->norm[i],
                   got->kring[i], got->vring[i], got->keys[i], got->values[i]};
    }
    bool same = true;
    for (int n = 1; n <= rows; ++n) {
        std::memset(ref, 0xa5, sizeof(State));
        std::memset(got, 0xa5, sizeof(State));
        for (int i = 0; i < layers; ++i) {
            auto* p = raw + 2 * i * bytes;
            Df2Mat weights[] = {{p, ref->keys[i], width, true}, {p + bytes, ref->values[i], width, true}};
            df2_gemm(weights, 2, in->codes, in->scales, k, n, &q);
            df2_kv_ring_bf16(ref->keys[i], ref->values[i], in->norm[i], in->pos, in->rope, ref->kring[i],
                             ref->vring[i], slots, n, 2, 1.e-6f, &q, ref->tag, &in->epoch);
        }
        df2_record_kv_all(desc, layers, 2, in->codes, in->scales, in->pos, in->rope, slots,
                          k, n, 1.e-6f, true, true, &q, got->tag, &in->epoch);
        q.wait_and_throw();
        same &= !std::memcmp(ref, got, sizeof(State));
    }
    check(same, "Qwen4 DFlash 2 history projections and BF16 rings match separate layers at widths 1-8");
    for (void* p : std::initializer_list<void*>{raw, panels, in, ref, got, desc}) sycl::free(p, q);
#endif
}

static void test_qwen4_q4_panels(sycl::queue& q) {
#if defined(STRATA_XMX_SG16)
    using namespace strata::kernels;
    if (!strata::qwen4_bmg::verify(q.get_device())) return;
    if (const auto* mode = std::getenv("STRATA_DF2_GEMM4"); mode && std::atoi(mode)) return;
    unsigned seed = 781039u;
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    constexpr int rows[] = {32, 48, 16}, width = 64, capacity = (32 + 48 + 16) * width + 16;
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
        for (int cols : {4, 5, 6, 7, 8, 9, 15, 16, 17, 62, 64}) {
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
              !df2_q4_panel_gemm(mat, panels, 2, xq, xd, k, 65, &q) &&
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

// Exercise the eight-token convolution on identical inputs with the original
// 256-work-item kernel and the resident B70 implementation. Check both views
// of its output along with the state used by the next draft layer.
static void check_qwen4_conv(sycl::queue& q) {
    using namespace strata::kernels;
    using strata::qwen4_bmg::resident_serving;
    if (!strata::qwen4_bmg::verify(q.get_device())) return;
    constexpr int rows = 8, width = 2048, count = rows * width;
    struct Input {
        float x[count], dyn[rows * 512], base[2 * width], residual[count], gamma[width];
    };
    struct Output {
        float h[count], xn[count], scales[count / 32];
        int8_t codes[count];
    };
    auto* in = sycl::malloc_shared<Input>(1, q);
    auto* out = sycl::malloc_shared<Output>(2, q);
    if (!in || !out) throw std::bad_alloc();
    const bool prior = resident_serving.load();
    unsigned seed = 147239;
    auto fill = [&](auto& plane) {
        for (float& v : plane) v = float((seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.f - 1.f;
    };
    for (int rep = 0; rep < 8; ++rep) {
        fill(in->x); fill(in->dyn); fill(in->base); fill(in->gamma); fill(in->residual);
        for (int fast : {0, 1}) {
            auto& y = out[fast];
            resident_serving.store(fast != 0);
            std::memset(&y, fast ? 0xa5 : 0x5a, sizeof(y));
            std::memcpy(y.h, in->residual, count * sizeof(float));
            df2_conv_rms_quant(in->x, in->dyn + 256, 512, in->base, y.h, in->gamma, y.xn,
                               rows, width, 16, 1.e-6f, y.codes, y.scales, &q);
            q.wait_and_throw();
        }
        if (std::memcmp(out, out + 1, sizeof(Output)))
            throw std::runtime_error("DFlash 2 convolution, RMSNorm or output quantization mismatch");
        // Reusing the seven non-anchor rows must give the selector
        // exactly the same scales and codes as quantizing them again.
        df2_quant_rows(out[1].xn + width, width, rows - 1, out[0].codes, out[0].scales, &q);
        q.wait_and_throw();
        if (std::memcmp(out[0].codes, out[1].codes + width, count - width) ||
            std::memcmp(out[0].scales, out[1].scales + width / 32, (count - width) / 32 * sizeof(float)))
            throw std::runtime_error("DFlash 2 selector lost the non-anchor activation rows");
    }
    resident_serving.store(prior);
    sycl::free(out, q);
    sycl::free(in, q);
    std::puts("PASS Qwen4 DFlash 2 convolution, state and quantization");
}
#endif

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
#ifdef STRATA_Q4_LITE
    if (!legacy) {
        check_qwen4_conv(*s);
        test_qwen4_heads(*s);
        test_qwen4_q4_panels(*s);
        test_qwen4_history(*s);
    }
#endif
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
