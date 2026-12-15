// Exercise causal and sparse attention, continued prompts and non-identity
// page tables. The sampled reference reads only selected cells from the
// original paged cache and accumulates both products in double precision.
#include "qwen4_qsa_prompt.hpp"
#include "qwen4_qsa_scores.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/kernels.hpp"
#include <cstring>
#include "strata/sycl_queue.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
namespace qsa = strata::prefill::qwen4_qsa;
using Half = sycl::half;
constexpr int dim = 256, heads = 16, width = heads * dim, cap = 2051, stride = width + 32;
struct Buffers {
    sycl::queue& q;
    std::vector<void*> all;
    template <class T> T* make(size_t n) {
        auto p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        all.push_back(p);
        return p;
    }
    template <class T> T* upload(const std::vector<T>& v) {
        auto p = make<T>(v.size());
        q.memcpy(p, v.data(), v.size() * sizeof(T));
        return p;
    }
    ~Buffers() {
        q.wait();
        for (auto p : all)
            sycl::free(p, q);
    }
};
bool check_topk(sycl::queue& q, int cells, bool radix = false) {
    using namespace strata::kernels;
    constexpr int rows = 37;
    const int pitch = cells / 4 + 2;
    Buffers buf{q, {}};
    std::mt19937 rng(3295 + cells);
    std::vector<float> scores(size_t(rows) * pitch);
    std::vector<int32_t> steps(rows * kStepCount);
    for (int t = 0; t < rows; ++t) {
        const int count = cells - rows + t + 1;
        auto* step = steps.data() + t * kStepCount;
        step[kStepNKv] = count;
        step[kStepNBid] = count / 4;
        step[kStepWidth] = cap;
        auto* row = scores.data() + size_t(t) * pitch;
        const int kind = t % 14;
        for (int b = 0; b < pitch; ++b) {
            const float x = float(int(rng() % 4096) - 2048);
            // Constant values, long ties and a mixture of signs. Include
            // very close neighbours that require the final radix pass.
            switch (kind) {
                case 0:
                    row[b] = .25f;
                    break;
                case 1:
                    row[b] = float(int(x) % 17);
                    break;
                case 2:
                    row[b] = 1.f + (x / 16777216.f);
                    break;
                case 3:
                    row[b] = (b & 1) ? -0.f : 0.f;
                    break;
                case 4:
                    row[b] = x;
                    break;
                case 5:
                case 6:
                    // The cutoff at either edge of the first histogram
                    // must restart from the entire ordered key.
                    row[b] = std::ldexp(4096.f + x, kind == 5 ? -24 : 4);
                    break;
                case 7:
                    // A narrow cutoff bin, including the partial last block.
                    row[b] = b < 540 || b == count / 4 ? 1.f + x / 65536.f : 0.f;
                    if (b < 500) row[b] = 8.f;
                    break;
                case 8:
                    // Resolve ties inside a compacted bin in original order.
                    row[b] = b % 127 == 0 || b == count / 4 ? 4.f : 0.f;
                    if ((b & 3) == 1 && b < 2033) row[b] = 16.f;
                    break;
                case 9:
                    row[b] = b % 17 == 0 ? INFINITY : b % 7 == 0 ? NAN : float(int(x) % 59);
                    break;
                case 10: row[b] = -INFINITY; break;
                case 11: row[b] = NAN; break;
                case 12: row[b] = b % 3 ? -INFINITY : float(b % 8); break;
                default:
                    // All four output alignments occur across odd-stride rows.
                    row[b] = float(int(rng() % 2048)) / 32.f;
            }
        }
        if (kind > 0 && kind <= 4 && count % 4) row[count / 4] = 1.e9f;
    }
    auto* src = buf.upload(scores);
    auto* st = buf.upload(steps);
    std::vector<int32_t> expected(rows * cap + 32, -1), got(expected);
    auto *ref = buf.upload(expected), *dst = buf.upload(got);
    if (qsa::select_blocks(q, src, st, rows, pitch, cap, dst, 8192) ||
        qsa::select_blocks(q, src, st, rows, pitch, cap, dst, 262145))
        return false;
    qsa_block_topk_ref(src, st, rows, pitch, cap, qsa_real_shapes(), ref, &q);
    if (radix) {
        if (!q4s_block_topk(src, st, rows, pitch, cap, qsa_real_shapes(), dst, &q, cells / 4 + 1)) return false;
    } else if (!qsa::select_blocks(q, src, st, rows, pitch, cap, dst, cells)) return false;
    q.memcpy(expected.data(), ref, expected.size() * sizeof(int32_t));
    q.memcpy(got.data(), dst, got.size() * sizeof(int32_t)).wait_and_throw();
    bool ok = expected == got;
    for (int i = rows * cap; i < int(got.size()); ++i)
        ok &= got[i] == -1;
    std::printf("block selection cells=%d %s\n", cells, ok ? "PASS" : "FAIL");
    return ok;
}

// Compare the exact native scorer with the existing subgroup reduction.
// The final block is the dead key, with 0 to 3 cells in the active tail.
bool check_native_selection(sycl::queue& q, int cells, int rows, bool rollback = false) {
    using namespace strata::kernels;
    const auto s = qsa_real_shapes();
    const int pitch = std::max(33792 / 4 + 2, cells / 4 + 1);
    const int active = rows <= 8 ? 0 : cells / 4 + 1;
    Buffers buf{q, {}};
    std::vector<int32_t> steps(rows * kStepCount);
    for (int i = 0; i < rows; ++i) qsa_step_fill(steps.data() + i * kStepCount, cells - rows + i, s);
    auto* st = buf.upload(steps);
    std::mt19937 rng(1143 + cells);
    auto data = [&](size_t n) {
        std::vector<float> f(n);
        for (auto& x : f) x = float(int(rng() % 8191) - 4095) / 1111.f;
        auto* values = buf.upload(f);
        q.wait_and_throw();
        return values;
    };
    const auto* pooled = data(size_t(cells / 4) * 128);
    const auto* query = data(size_t(rows) * 512);
    const auto* dead = data(128);
    auto* scores = buf.make<float>(size_t(rows) * pitch);
    auto* ids = buf.make<int32_t>(size_t(rows) * cap);
    std::vector<float> ref(size_t(rows) * pitch), got(ref.size());
    std::vector<int32_t> sel(size_t(rows) * cap), trial(sel.size());
    if (rollback) {
        const bool score = q4s_block_scores(pooled, dead, query, st, rows, pitch, s, scores, &q, active);
        const bool select = q4s_block_topk(scores, st, rows, pitch, cap, s, ids, &q, active);
        std::printf("Q4S rollback rows=%d scorer=%d selector=%d\n", rows, int(score), int(select));
        return !score && !select;
    }
    if (q4s_block_scores(pooled, dead, query, st, rows, pitch, s, scores, &q, pitch + 1)) return false;
    if (q4s_block_topk(scores, st, rows, pitch, cap - 1, s, ids, &q, active)) return false;
    qsa_block_scores(pooled, dead, query, st, rows, pitch, s, scores, &q, active);
    qsa_block_topk_ref(scores, st, rows, pitch, cap, s, ids, &q);
    q.memcpy(ref.data(), scores, ref.size() * sizeof(float));
    q.memcpy(sel.data(), ids, sel.size() * sizeof(int32_t)).wait_and_throw();
    q.memset(scores, 0xff, ref.size() * sizeof(float));
    q.memset(ids, 0xff, sel.size() * sizeof(int32_t));
    if (!q4s_block_scores(pooled, dead, query, st, rows, pitch, s, scores, &q, active) ||
        !q4s_block_topk(scores, st, rows, pitch, cap, s, ids, &q, active)) return false;
    q.memcpy(got.data(), scores, got.size() * sizeof(float));
    q.memcpy(trial.data(), ids, trial.size() * sizeof(int32_t)).wait_and_throw();
    for (int r = 0; r < rows; ++r) {
        const auto* step = steps.data() + r * kStepCount;
        if (std::memcmp(ref.data() + r * pitch, got.data() + r * pitch, (step[kStepNBid] + 1) * sizeof(float)) ||
            std::memcmp(sel.data() + r * cap, trial.data() + r * cap, step[kStepWidth] * sizeof(int32_t))) return false;
    }
    std::printf("Q4S selection cells=%d rows=%d PASS\n", cells, rows);
    return true;
}

bool check_queries(sycl::queue& q, int rows, int pos) {
    using namespace strata::prefill;
    constexpr float eps = 1.e-6f;
    const size_t n = size_t(rows) * width;
    std::mt19937 rng(3251 + rows);
    std::uniform_real_distribution<float> u(-.75f, .75f);
    std::vector<float> input(2 * n), weights(dim), expected(n + 32, -55.f), got(expected);
    for (float& x : input)
        x = u(rng);
    for (float& x : weights)
        x = u(rng);
    Buffers buf{q, {}};
    auto *src = buf.upload(input), *norm = buf.upload(weights);
    auto *ref = buf.upload(expected), *dst = buf.upload(got);
    const auto scaling = strata::kernels::rope_scaling();
    split_q(src, ref, rows, &q);
    rms_rows(ref, norm, rows * heads, dim, dim, eps, &q);
    rope(ref, rows, heads, dim, width, pos, scaling, &q);
    if (qsa::prepare_queries(q, src, norm, dst, 0, pos, eps, scaling) ||
        !qsa::prepare_queries(q, src, norm, dst, rows, pos, eps, scaling))
        return false;
    q.memcpy(expected.data(), ref, expected.size() * sizeof(float));
    q.memcpy(got.data(), dst, got.size() * sizeof(float)).wait_and_throw();
    bool ok = std::memcmp(expected.data(), got.data(), got.size() * sizeof(float)) == 0;
    std::printf("query prep rows=%d first=%d %s\n", rows, pos, ok ? "PASS" : "FAIL");
    return ok;
}

// The second batch begins at a nonzero query offset and ends in a partial
// tile. Check full and incomplete indexer blocks and protect the row tail.
bool check_scores(sycl::queue& q, int cells, int offset) {
    using namespace strata::kernels;
    constexpr int tokens = 259, features = 128;
    const int blocks = cells / 4, pitch = blocks + 2;
    std::mt19937 rng(5256 + cells);
    std::normal_distribution<float> draw;
    std::vector<float> keys(blocks * features), query(tokens * 4 * features), dead(features);
    for (auto* v : {&keys, &query, &dead})
        for (auto& x : *v)
            x = draw(rng);
    std::vector<int32_t> steps(tokens * kStepCount);
    for (int i = 0; i < tokens; i++) {
        const int n = cells - tokens + 1 + i;
        steps[i * kStepCount + kStepNKv] = n;
        steps[i * kStepCount + kStepNBid] = n / 4;
    }
    Buffers buf{q, {}};
    const size_t kbytes = size_t((blocks + 15) / 16 * 16) * features * sizeof(float);
    const size_t qbytes = size_t((tokens + 1) / 2 * 8) * features * sizeof(float);
    std::vector<float> got(size_t(pitch) * 256 + 32);
    auto* pooled = buf.make<float>(keys.size() + offset) + offset;
    q.memcpy(pooled, keys.data(), keys.size()*sizeof(float));
    qsa::ScorePlan p{pooled,
                     buf.upload(query),
                     buf.upload(dead),
                     buf.upload(steps),
                     blocks,
                     tokens,
                     pitch,
                     buf.make<uint8_t>(kbytes),
                     kbytes,
                     buf.make<uint8_t>(qbytes),
                     qbytes,
                     buf.make<float>(got.size())};
    auto small = p;
    --small.key_bytes;
    if (qsa::prepare_scores(q, small)) return false;
    small = p;
    --small.query_bytes;
    if (qsa::prepare_scores(q, small) || !qsa::prepare_scores(q, p)) return false;
    if (qsa::score_blocks(q, p, 1, 256, blocks) || qsa::score_blocks(q, p, 256, 4, blocks)) return false;
    double se = 0, ss = 0;
    for (int start : {0, 256}) {
        const int count = std::min(256, tokens - start);
        int last = steps[(start + count - 1) * kStepCount + kStepNBid];
        q.fill(p.scores, -123.f, got.size());
        if (!qsa::score_blocks(q, p, start, count, last)) return false;
        q.memcpy(got.data(), p.scores, got.size() * sizeof(float)).wait_and_throw();
        for (size_t i = size_t(pitch) * count; i < got.size(); i++)
            if (got[i] != -123.f) return false;
        for (int r : {0, count / 2, count - 1}) {
            const int t = start + r, n = steps[t * kStepCount + kStepNKv];
            if (got[(r + 1) * pitch - 1] != -123.f) return false;
            for (int b = 0; b <= n / 4; b++) {
                auto* k = b == n / 4 ? dead.data() : keys.data() + b * features;
                double score = 0;
                for (int h = 0; h < 4; h++) {
                    double d = 0;
                    for (int j = 0; j < features; j++)
                        d += double(k[j]) * query[(4 * t + h) * features + j];
                    score += std::max(0., d);
                }
                const double v = got[r * pitch + b];
                if (b == n / 4 && n % 4 != 0) {
                    if (std::abs(v - 1.e9 - score) > 64.) return false;
                } else {
                    se += (v - score) * (v - score);
                    ss += score * score;
                }
            }
        }
    }
    const double rel = std::sqrt(se / ss);
    std::printf("block scores cells=%d offset=%d relative L2 %.4g %s\n", cells, offset, rel, rel < 2.e-6 ? "PASS" : "FAIL");
    return rel < 2.e-6;
}

bool check(sycl::queue& q, int first, int rows, int zero_group = -1) {
    const int cells = first + rows, pages = (cells + 3) / 4, pool = pages * 8;
    std::mt19937 rng(4381 + first + rows);
    std::uniform_real_distribution<float> sample(-1.5f, 1.5f), scale(.002f, .035f);
    std::vector<int32_t> table(pages), ids(size_t(rows) * cap, -1);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    std::vector<int8_t> k(pool * dim), v(pool * dim);
    std::vector<Half> ks(pool * 4), vs(pool * 4);
    for (auto& b : k)
        b = int(rng() % 255) - 127;
    for (auto& b : v)
        b = int(rng() % 255) - 127;
    for (auto& b : ks)
        b = scale(rng);
    for (auto& b : vs)
        b = scale(rng);
    auto physical = [&](int cell, int head) { return (table[cell / 4] * 2 + head / 8) * 4 + cell % 4; };
    // Exercise a zero normalization peak on both packed and sparse pages.
    if (zero_group >= 0)
        for (int i = 0; i < cells; ++i)
            for (int h : {0, 8})
                vs[physical(i, h) * 4 + zero_group] = Half(0.f);
    // Poison the last page outside the logical context.
    for (int i = cells; i < pages * 4; ++i)
        for (int h : {0, 8})
            for (int g = 0; g < 4; ++g)
                vs[physical(i, h) * 4 + g] = Half(NAN);
    std::vector<float> x(size_t(rows) * width), gate(x.size() * 2);
    for (auto& b : x)
        b = sample(rng);
    for (auto& b : gate)
        b = sample(rng);
    std::fill_n(x.begin(), dim, 0.f);
    for (int t = 0; t < rows; ++t) {
        const int n = first + t + 1;
        auto* p = ids.data() + t * cap;
        if (n <= cap)
            std::iota(p, p + n, 0);
        else {
            // Some queries leave one or more entire 128-cell tiles empty.
            const int skip = n - cap;
            const int at = t % 3 ? int(rng() % cap) : 0;
            for (int j = 0; j < cap; ++j)
                p[j] = j + (j >= at ? skip : 0);
        }
    }
    Buffers buf{q, {}};
    strata::kernels::QsaAttnPools pools{};
    pools.k_q = buf.upload(k);
    pools.v_q = buf.upload(v);
    pools.k_scale = reinterpret_cast<uint16_t*>(buf.upload(ks));
    pools.v_scale = reinterpret_cast<uint16_t*>(buf.upload(vs));
    pools.page_table = buf.upload(table);
    std::vector<uint16_t> y(size_t(rows) * stride + 32, 0xbeef);
    auto out = buf.upload(y);
    const size_t bytes = size_t(rows) * 2048 * 4;
    qsa::Inputs a{buf.upload(x), buf.upload(gate),         pools, buf.upload(ids), out, cells, rows, cap,
                  stride,        buf.make<uint8_t>(bytes), bytes};
    if (rows >= 8) {
        using namespace strata::kernels;
        const auto shape = qsa_real_shapes();
        const int start = rows - 8;
        std::vector<int32_t> query_steps(8 * kStepCount);
        for (int i = 0; i < 8; ++i) qsa_step_fill(query_steps.data() + i * kStepCount, first + start + i, shape);
        auto* st = buf.upload(query_steps);
        auto* tmp = buf.make<float>(8 * qsa_decode_attn_scratch_floats(cap, shape));
        const auto* src = a.query + size_t(start) * width;
        const auto* selected = a.ids + size_t(start) * cap;
        auto* values = buf.make<float>(8 * width);
        if (q4s_attention_int8(src, pools, selected, st, cap, shape, tmp, values, 9, &q)) return false;
        for (int count : {1, 3, 4, 6, 8}) {
            std::vector<float> ref(size_t(count) * width), fast(ref.size());
            qsa_decode_attn_batch(src, pools, selected, st, cap, shape, tmp, values, count, &q);
            q.memcpy(ref.data(), values, ref.size() * sizeof(float)).wait_and_throw();
            q.memset(values, 0xff, fast.size() * sizeof(float));
            if (!q4s_attention_int8(src, pools, selected, st, cap, shape, tmp, values, count, &q)) return false;
            q.memcpy(fast.data(), values, fast.size() * sizeof(float)).wait_and_throw();
            if (std::memcmp(ref.data(), fast.data(), ref.size() * sizeof(float))) return false;
        }
    }
    auto small = a;
    small.bytes = 1;
    if (cells <= 4096 && qsa::run(q, small)) return false;
    if (cells > 4096) {
        auto unaligned = a;
        ++unaligned.pools.k_scale;
        if (qsa::run(q, unaligned)) return false;
        a.scratch = nullptr;
        a.bytes = 0;
    }
    auto long_prompt = a;
    long_prompt.cells = 262145;
    if (qsa::run(q, long_prompt)) return false;
    if (!qsa::run(q, a)) return false;
    q.memcpy(y.data(), out, y.size() * 2).wait_and_throw();
    for (int t = 0; t < rows; ++t) {
        for (int j = width; j < stride; ++j)
            if (y[size_t(t) * stride + j] != 0xbeef) return false;
        for (int j = 0; j < width; ++j) {
            const float value = float(sycl::bit_cast<Half>(y[size_t(t) * stride + j]));
            if (!std::isfinite(value) || ((j % dim) / 64 == zero_group && value != 0.f)) return false;
        }
    }
    for (size_t j = size_t(rows) * stride; j < y.size(); ++j)
        if (y[j] != 0xbeef) return false;
    double se = 0, ss = 0, worst = 0;
    for (int t : {0, 1, rows / 2, rows - 1, 2050 - first, 2051 - first}) {
        if (t < 0 || t >= rows) continue;
        const int count = std::min(cap, first + t + 1);
        for (int h = 0; h < heads; ++h) {
            double peak = -INFINITY;
            std::vector<double> scores(count);
            for (int i = 0; i < count; ++i) {
                const int r = physical(ids[size_t(t) * cap + i], h);
                double score = 0;
                for (int d = 0; d < dim; ++d)
                    score += double(x[(t * heads + h) * dim + d]) * k[r * dim + d] * float(ks[r * 4 + d / 64]);
                scores[i] = score / 16.;
                peak = std::max(peak, scores[i]);
            }
            std::array<double, dim> o{};
            double sum = 0;
            for (int i = 0; i < count; ++i) {
                const int r = physical(ids[size_t(t) * cap + i], h);
                const double w = std::exp(scores[i] - peak);
                sum += w;
                for (int d = 0; d < dim; ++d)
                    o[d] += w * v[r * dim + d] * float(vs[r * 4 + d / 64]);
            }
            for (int d = 0; d < dim; ++d) {
                double z = gate[(t * heads + h) * dim * 2 + dim + d];
                const double expected = o[d] / sum / (1 + std::exp(-z));
                const double diff = float(sycl::bit_cast<Half>(y[size_t(t) * stride + h * dim + d])) - expected;
                se += diff * diff;
                ss += expected * expected;
                worst = std::max(worst, std::abs(diff));
            }
        }
    }
    double rel = std::sqrt(se / ss);
    bool pass = rel < 8.e-4 && worst < .003;
    std::printf("cells=%d rows=%d zero_group=%d relative L2 %.4g max %.4g %s\n", cells, rows, zero_group, rel, worst,
                pass ? "PASS" : "FAIL");
    return pass;
}
} // namespace
int main(int argc, char** argv) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage || strata::intel_gpu_xe3(q.get_device()))
        return 77;
    if (argc == 2 && std::strcmp(argv[1], "--rollback") == 0)
        return check_native_selection(q, 4096, 128, true) && check_native_selection(q, 34815, 8, true) ? 0 : 1;
    // Include the last (possibly partial) dead-key block in the 8,704-block limit.
    for (int cells : {1024, 2051, 2052, 4095, 4096, 8191, 8192, 16383, 16384, 32768, 34812, 34815}) {
        if (!check_topk(q, cells, true)) return 1;
        for (int n : {1, 3, 6, 8})
            if (!check_native_selection(q, cells, n)) return 1;
    }
    if (!check_native_selection(q, 4096, 256) || !check_native_selection(q, 4095, 129)) return 1;
    if (!check_queries(q, 257, 204800) || !check_queries(q, 2547, 0)) return 1;
    for (int cells : {8193, 16384, 16385, 32767, 32768, 32769, 34816, 57344, 57345, 65536, 131071, 249856, 262144})
        if (!check_topk(q, cells)) return 1;
    for (int offset : {0, 4, 8, 12})
        if (!check_scores(q, 4095, offset) || !check_scores(q, 8192, offset)) return 1;
    return check(q, 0, 257) && check(q, 0, 2547) && check(q, 2203, 1536) && check(q, 0, 4096) && check(q, 2, 4095) &&
                   check(q, 32510, 257) && check(q, 0, 257, 3) && check(q, 32510, 257, 1)
               ? 0
               : 1;
}
