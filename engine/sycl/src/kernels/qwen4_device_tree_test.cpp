#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>
#include "qwen4_tree.hpp"
#include "qwen4_draft_paths.hpp"
#include "../qwen4_bmg.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/core/qwen4_tree_context.hpp"
struct Node {
    int token, parent, depth;
    float reach;
};
static std::vector<Node> reference(int rows, float cut, const std::vector<float>& unary, const std::vector<int>& ids,
                                   const std::vector<uint16_t>& pred, const std::vector<uint16_t>& succ, const std::vector<float>& h) {
    auto bf = [](uint16_t x) { return sycl::bit_cast<float>(uint32_t(x) << 16); };
    std::vector<Node> tree{{0, -1, 0, 1.0f}}, front;
    for (int node = 0; node < rows; ++node) {
        const auto last = tree[node];
        int d = last.depth;
        if (d < rows) {
            float s[16];
            float hi = -INFINITY, sum = 0;
            for (int j = 0; j < 16; ++j) {
                int token = ids[d * 16 + j];
                s[j] = unary[d * 16 + j];
                for (int k = 0; k < 256; ++k)
                    s[j] += bf(pred[last.token * 256 + k]) * h[d * 256 + k] * bf(succ[token * 256 + k]);
                hi = std::max(hi, s[j]);
            }
            for (float a : s)
                sum += std::exp(a - hi);
            for (int j = 0; j < 16; ++j)
                front.push_back({ids[d * 16 + j], node, d + 1, last.reach * std::exp(s[j] - hi) / sum});
        }
        auto best = std::max_element(front.begin(), front.end(), [](auto a, auto b) { return a.reach < b.reach; });
        if (best == front.end() || best->reach < cut) break;
        tree.push_back(*best);
        front.erase(best);
    }
    return tree;
}

// A winning path can skip several siblings. Preserve the leaf's bonus
// token, keep the row mapping for the commit kernels, and reset on fallback.
static void check_paths() {
    strata::core::Qwen4TreeWindow tree;
    const int32_t links[8] = {-1, 0, 0, 1, 2, 4, 4, 6};
    tree.begin(8, links, 4095);
    int32_t ids[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    int32_t outputs[8] = {12, 13, 14, 99, 16, 32, 17, 44};
    if (!tree.active() || tree.max_depth(8) != 4 || tree.accept(8, ids, outputs) != 4) throw std::runtime_error("wrong winning branch");
    const int32_t path[] = {0, 2, 4, 6, 7}, values[] = {10, 12, 14, 16, 17, 44};
    for (int i = 0; i < 5; ++i)
        if (tree.winner(i) != path[i] || ids[i] != values[i] || outputs[i] != values[i + 1])
            throw std::runtime_error("incorrect tree compaction");
    tree.begin(3, links, 2048);
    outputs[0] = 123;
    if (tree.accept(3, ids, outputs) != 0 || tree.winner(0) != 0 || outputs[0] != 123) throw std::runtime_error("tree rejected root");
    tree.reset();
    if (tree.active()) throw std::runtime_error("active tree after reset");
    tree.begin(2, links, 17);
    if (tree.active()) throw std::runtime_error("linear proposal must use ordinary graph");
}

static void check_draft_block(sycl::queue& q) {
    using namespace strata::kernels;
    using strata::qwen4_bmg::resident_serving;
    if (!strata::qwen4_bmg::verify(q.get_device())) return;
    constexpr int ring = 2064, rows = 8, width = 2048, cells = rows * width;
    struct Input {
        float x[cells], dyn[rows * 512], base[2 * width], residual[cells], gamma[width];
        float kr[ring * 256], vr[ring * 256], kb[rows * 256], vb[rows * 256];
        int64_t tag[ring];
        int32_t anchor, epoch;
    };
    struct Output {
        float h[cells], xn[cells];
        int8_t q[cells], attn[cells];
        float scales[cells / 32], attn_scales[cells / 32];
    };
    auto input = std::make_unique<Input>();
    auto reference = std::make_unique<Output>(), result = std::make_unique<Output>();
    uint32_t seed = 1147;
    auto fill = [&](auto& a) {
        for (auto& x : a) x = float((seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.f - 1.f;
    };
    fill(input->x); fill(input->dyn); fill(input->base); fill(input->residual); fill(input->gamma);
    fill(input->kr); fill(input->vr); fill(input->kb); fill(input->vb);
    auto* in = sycl::malloc_device<Input>(1, q);
    auto* out = sycl::malloc_device<Output>(1, q);
    auto* scratch = sycl::malloc_device<float>(kDf2PartChunks * 4 * 32 * 130, q);
    if (!in || !out || !scratch) throw std::bad_alloc();
    const auto previous = resident_serving.load();
    for (int anchor : {0, 67, 4097}) {
        input->anchor = anchor;
        input->epoch = 5;
        std::fill_n(input->tag, ring, -1);
        for (int p = std::max(0, anchor - ring); p < anchor; ++p)
            if (p % 11) input->tag[p % ring] = (int64_t(input->epoch) << 32) | p;
        q.memcpy(in, input.get(), sizeof(Input));
        for (int window : {64, 65, 256, 512, 513, 2048}) {
            for (bool fast : {false, true}) {
                resident_serving.store(fast);
                q.memset(out, fast ? 0xa5 : 0x5a, sizeof(Output));
                q.memcpy(out->h, in->residual, cells * sizeof(float));
                df2_conv_rms_quant(in->x, in->dyn + 256, 512, in->base, out->h, in->gamma, out->xn, rows,
                                   width, 16, 1.e-6f, out->q, out->scales, &q);
                df2_attention(out->xn, in->kr, in->vr, in->kb, in->vb, &in->anchor, ring, window, 16, 2,
                              scratch, out->attn, out->attn_scales, &q, in->tag, &in->epoch, true);
                q.memcpy(fast ? result.get() : reference.get(), out, sizeof(Output)).wait_and_throw();
            }
            if (std::memcmp(reference.get(), result.get(), sizeof(Output)))
                throw std::runtime_error("DFlash2 Qwen4 draft block mismatch");
        }
    }
    resident_serving.store(previous);
    sycl::free(scratch, q);
    sycl::free(out, q);
    sycl::free(in, q);
    std::puts("PASS Qwen4 DFlash2 convolution and attention across short and wrapped contexts");
}

int main() {
    check_paths();
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    check_draft_block(q);
    constexpr int R = 7, S = 16, K = 256, V = 1 + R * S;
    std::vector<float> h(R * K), unary(R * S);
    std::vector<uint16_t> p(V * K), s(V * K);
    std::vector<int> ids(R * S);
    for (int i = 0; i < R * S; ++i)
        ids[i] = i + 1;
    auto copy = [&](auto& v) {
        using T = typename std::remove_reference_t<decltype(v)>::value_type;
        auto* a = sycl::malloc_device<T>(v.size(), q);
        if (!a) throw std::bad_alloc();
        q.memcpy(a, v.data(), v.size() * sizeof(T));
        return a;
    };
    auto* hp = copy(h);
    auto* uv = copy(unary);
    auto* ip = copy(ids);
    auto* pp = copy(p);
    auto* sp = copy(s);
    int* anchor = sycl::malloc_device<int>(1, q);
    int* output = sycl::malloc_device<int>(64, q);
    namespace paths = strata::kernels::draft_paths;
    auto* options = static_cast<paths::Options*>(sycl::malloc_device(paths::work_bytes, q));
    if (!options) throw std::bad_alloc();
    q.memset(anchor, 0, sizeof(int));
    for (int pattern = 0; pattern < 3; ++pattern) {
        std::fill(h.begin(), h.end(), 0.0f);
        std::fill(p.begin(), p.end(), 0);
        std::fill(s.begin(), s.end(), 0);
        for (int d = 0; d < R; ++d)
            for (int j = 0; j < S; ++j) {
                unary[d * S + j] = pattern == 0 ? 0.f : pattern == 1 ? -float(j) * 2.f : -float(j) / 16.f;
                if (pattern == 2) {
                    // One exact nonzero component per predecessor: conditional ranking
                    // changes across siblings.
                    h[d * K + (j % 4)] = 1.f;
                    p[(1 + d * S + j) * K + (j % 4)] = 0x4000;
                    s[(1 + d * S + j) * K + ((j + 1) % 4)] = 0x4040;
                }
            }
        q.memcpy(hp, h.data(), h.size() * 4);
        q.memcpy(uv, unary.data(), unary.size() * 4);
        q.memcpy(pp, p.data(), p.size() * 2);
        q.memcpy(sp, s.data(), s.size() * 2);
        for (int n : {1, 2, 5, 7})
            for (float cut : {0.f, .2f, .95f}) {
                std::array<int, 64> actual{};
                q.memset(output, 0xa5, sizeof(actual));
                strata::kernels::df2_select(hp, uv, ip, pp, sp, K, n, anchor, output,
                                             reinterpret_cast<float*>(output + 16), &q);
                strata::kernels::df2_device_tree(hp, uv, ip, pp, sp, K, n, anchor, output, &q, cut);
                q.memcpy(actual.data(), output, actual.size() * sizeof(int)).wait_and_throw();
                if (strata::qwen4_bmg::is_battlemage(q.get_device())) {
                    std::array<int, 64> paired{};
                    q.memset(output, 0xa5, sizeof(paired));
                    paths::links(&q, hp, uv, ip, pp, sp, n, anchor, options);
                    paths::walk(&q, options, ip, anchor, n, output, cut);
                    q.memcpy(paired.data(), output, sizeof(paired)).wait_and_throw();
                    if (actual != paired) throw std::runtime_error("DFlash tokens, probabilities or tree differ");
                }
                auto ref = reference(n, cut, unary, ids, p, s, h);
                if (actual[56] != int(ref.size())) {
                    std::fprintf(stderr, "tree count differs: pattern=%d draft=%d threshold=%g got=%d expected=%zu\n", pattern, n,
                                 double(cut), actual[56], ref.size());
                    return 1;
                }
                for (int i = 0; i < int(ref.size()); ++i)
                    if (actual[32 + i] != ref[i].token || actual[40 + i] != ref[i].parent || actual[48 + i] != ref[i].depth)
                        throw std::runtime_error("tree token, parent or depth differs");
                if (pattern == 0 && n == 7 && cut == 0 && (actual[56] != 8 || actual[39] != 7))
                    throw std::runtime_error("missing non-top-three children");
            }
    }
    for (void* v : std::vector<void*>{hp, uv, ip, pp, sp, anchor, output, options})
        sycl::free(v, q);
    std::puts("PASS 36 selector comparisons, including seven siblings and "
              "predecessor-dependent paths");
}
