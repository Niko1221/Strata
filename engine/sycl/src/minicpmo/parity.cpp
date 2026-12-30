// No download. Exercise the causal panel boundary, a partial decode split,
// non-text RoPE, and both GGUF expert tile sizes including odd tails.
#include "engine.hpp"
#include "projection.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/sycl_queue.hpp"
#ifdef STRATA_MINICPMO_TLA
#include "panels.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <numeric>
#include <type_traits>

namespace {
using namespace strata::minicpmo;
namespace k = strata::kernels;

void draft_history() {
    using H = DraftHistory;
    for (int n : {31, 8192, 8193, 12465, 32768, MaxContext - 1}) {
        const H h = H::prompt(n);
        std::vector<int> expected;
        for (int i = 0; i < n; ++i) {
            if (n <= Draft::History || i < H::Lead || i >= n - (H::Span - H::Lead - H::Middle)) {
                expected.push_back(i);
                continue;
            }
            for (int k = 0; k < H::Middle / H::Tile; ++k) {
                const int index = k * ((n - H::Span + H::Middle) / H::Tile) / (H::Middle / H::Tile);
                if ((i - H::Lead) / H::Tile == index) expected.push_back(i);
            }
        }
        int consumed = 0;
        for (int i = 0; i < n; ++i) {
            if (h.before(i) != consumed) throw std::runtime_error("Invalid DSpark tap offset");
            if (expected.at(consumed) == i) {
                if (h.absolute(consumed++) != i) throw std::runtime_error("Invalid DSpark RoPE position");
            }
        }
        if (consumed != int(expected.size()) || h.before(n) != consumed || h.absolute(consumed + 7) != n + 7)
            throw std::runtime_error("Invalid DSpark prompt boundary");
        // One full ring after a wrap must still have unique physical cells.
        constexpr int extra = 15;
        const int prefix = h.removed ? H::Lead : 0;
        const int size = h.limit() + extra;
        std::vector<int> written(size);
        for (int i = 0; i < size; ++i)
            if (written.at(h.cell(i < prefix ? i : i + 12921, extra))++)
                throw std::runtime_error("DSpark cache alias after wrap");
    }
}

struct Test {
    sycl::queue& q;
    Memory arena;
    std::mt19937 random{9131};

    explicit Test(sycl::queue& queue) : q(queue), arena(q) {}

    float sample() { return float(int(random() % 2049) - 1024) / 1024.f; }

    template <class T> T* put(const std::vector<T>& values) {
        auto* p = arena.alloc<T>(values.size());
        q.memcpy(p, values.data(), values.size() * sizeof(T)).wait_and_throw();
        return p;
    }

    void draft_packing() {
        // Compare the packed input, including the FP16 rounding, so a
        // dropped intermediate cast cannot hide behind a greedy match.
        constexpr int hidden = 6144, size = 16 * hidden;
        std::vector<float> gu(2 * size);
        for (auto& f : gu) f = 11.f * sample();
        std::fill_n(gu.data(), 128, 0.f);
        const auto* input = put(gu);
        auto* x = arena.alloc<Half>(size);
        q.parallel_for(sycl::range<1>(size), [=](sycl::id<1> i) {
            const int j = int(i[0]) + int(i[0]) / hidden * hidden;
            const float a = input[j];
            x[i] = Half(a * input[j + hidden] / (1.f + sycl::exp(-a)));
        });
        auto old = draft_op::create(arena, hidden, 16, false);
        auto fused = draft_op::create(arena, hidden, 16, false);
        draft_op::pack<false>(q, old, x, 16);
        draft_op::pack_swiglu(q, fused, input);
        auto check = [&](const void* a, const void* b, size_t bytes) {
            std::vector<uint8_t> wanted(bytes), actual(bytes);
            q.memcpy(wanted.data(), a, bytes);
            q.memcpy(actual.data(), b, bytes).wait_and_throw();
            if (wanted != actual) throw std::runtime_error("DSpark activation packing mismatch");
        };
        check(old.code, fused.code, size);
        check(old.scale, fused.scale, size / 128 * sizeof(float));
        std::printf("DSpark activation codes and scales match for 16 rows\n");
    }

    void routing() {
        constexpr int rows = Draft::MaxStep;
        constexpr int n = rows * Routes;
        constexpr int stride = 128;
        auto* cache = arena.alloc<uint8_t>((Experts + 1) * stride);
        Workspace w{};
        std::vector<float> scores(rows * (Experts + 1));
        w.scores = arena.alloc<float>(scores.size());
        w.weights = arena.alloc<float>(n);
        w.slots = arena.alloc<int>(n);
        w.entry = arena.alloc<int>(n);
        w.groups = arena.alloc<int>(2);
        w.starts = arena.alloc<int>(n + 1);
        w.blobs = arena.alloc<unsigned long long>(n);
        for (int m = 2; m <= rows; ++m) {
            for (int test = 0; test < 3; ++test) {
                for (int i = 0; i < int(scores.size()); ++i) {
                    const int row = i / (Experts + 1), expert = i % (Experts + 1);
                    // Equal scores, disjoint runs, then shared and unique hits.
                    scores[i] = test == 0   ? 0.f
                                : test == 1 ? float((expert + row * Top) % Experts) / 64.f
                                            : sample() + (expert % 31 == 0 ? 1.f : 0.f);
                }
                q.memcpy(w.scores, scores.data(), scores.size() * sizeof(float));
                route_window(q, w, cache, stride, m);
                auto get = [&](auto* p, int count) {
                    using T = std::remove_pointer_t<decltype(p)>;
                    std::vector<T> a(count);
                    q.memcpy(a.data(), p, count * sizeof(T)).wait_and_throw();
                    return a;
                };
                const auto groups = get(w.groups, 1).front();
                if (groups < Routes || groups > m * Routes) throw std::runtime_error("Bad route count");
                auto ptr = get(w.blobs, groups);
                auto starts = get(w.starts, groups + 1);
                auto slots = get(w.slots, m * Routes);
                auto token = get(w.entry, m * Routes);
                std::vector<std::vector<int>> hits(Experts + 1);
                std::vector<int> order;
                for (int row = 0; row < m; ++row) {
                    std::array<int, Experts> ids;
                    std::iota(ids.begin(), ids.end(), 0);
                    const auto* z = scores.data() + row * (Experts + 1);
                    std::stable_sort(ids.begin(), ids.end(), [z](int a, int b) { return z[a] > z[b]; });
                    for (int j = 0; j < Routes; ++j) {
                        const int e = j == Top ? Experts : ids[j];
                        if (hits[e].empty()) order.push_back(e);
                        hits[e].push_back(row * Routes + j);
                    }
                }
                if (int(order.size()) != groups || starts.front() != 0) throw std::runtime_error("Bad route groups");
                int at = 0;
                for (int i = 0; i < groups; ++i) {
                    const int e = order[i];
                    if (ptr[i] != reinterpret_cast<unsigned long long>(cache + e * stride))
                        throw std::runtime_error("Bad expert address");
                    for (int slot : hits[e]) {
                        if (slots[at] != slot || token[at] != slot / Routes)
                            throw std::runtime_error("Bad destination");
                        ++at;
                    }
                    if (starts[i + 1] != at) throw std::runtime_error("Bad run length");
                }
            }
        }
        std::puts("Resident routes match for 2..8 rows including ties and duplicate experts");
    }

    // Exercise equal, odd and even expert runs with reversed output ranks.
    // Compare to the generic kernels on the original GGUF representation.
    void routed(int type, int rows) {
        const int m = rows * Routes;
        auto l = k::native_expert_layout(12, type, Width, Hidden);
        const size_t bytes = l.bytes;
        std::vector<uint8_t> source(bytes * Routes);
        for (auto& v : source) v = random();
        auto half = [&](size_t off, float scale) {
            Half h = float(int(random() % 4000) - 2000) * scale;
            std::memcpy(source.data() + off, &h, 2);
        };
        for (int i = 0; i < Routes; i++) {
            size_t k = 0;
            for (; k < (type == 12 ? bytes : l.down_off); k += 144) {
                half(i * bytes + k, 1.5e-7f);
                half(i * bytes + k + 2, 1.7e-6f);
            }
            for (; k < bytes; k += 210) half(i * bytes + k + 208, 6.e-9f);
        }
        std::vector<uint8_t> packed(source);
        if (type == 14)
            for (int i = 0; i < Routes; i++)
                pack_down(packed.data() + bytes * i + l.down_off, source.data() + bytes * i + l.down_off);
        auto* raw = put(source);
        auto* cooked = put(packed);
        std::vector<int> starts(m + 1), tokens(m), rank(m);
        std::vector<unsigned long long> p0(m), p1(m);
        int ng = 0;
        for (int i = 0; i < m;) {
            int take = std::min(m - i, ng % (rows) + 1);
            starts[ng] = i;
            p0[ng] = reinterpret_cast<unsigned long long>(raw + (ng % Routes) * bytes);
            p1[ng] = reinterpret_cast<unsigned long long>(cooked + (ng % Routes) * bytes);
            ++ng;
            for (int j = 0; j < take; j++) {
                tokens[i] = i % rows;
                rank[i] = m - 1 - i;
                ++i;
            }
        }
        starts[ng] = m;
        std::vector<float> x(rows * Width);
        for (auto& v : x) v = float(int(random() % 10001) - 5000) / 955.3f;
        auto *g0 = put(p0), *g1 = put(p1);
        auto *begin = put(starts), *count = put(std::vector<int>{ng, 0}), *tok = put(tokens), *dest = put(rank);
        auto* input = arena.alloc<uint8_t>(rows * Width * 36 / 32);
        auto* norm = put(x);
        k::quantize_q8_1_rows(norm, rows, Width, input, &q);
        size_t scratch = k::native_expert_scratch_bytes(m, Hidden);
        auto *tmp = arena.alloc<uint8_t>(scratch), *tmp1 = arena.alloc<uint8_t>(scratch);
        auto *y0 = arena.alloc<float>(m * Width), *y1 = arena.alloc<float>(m * Width);
        auto* pack = arena.alloc<Half>(rows * 8 * Width);

        q.memset(y0, 0x55, m * Width * 4);
        q.memset(y1, 0x84, m * Width * 4);
        k::native_expert_grouped(l, g0, begin, count, dest, tok, m, m, input, tmp, y0, &q);
        if (rows <= Draft::MaxStep) {
            constexpr int cols = Experts + 1;
            std::vector<float> router(cols * Width);
            for (auto& f : router) f = sample();
            const auto* weights = put(router);
            auto *a = arena.alloc<float>(rows * cols), *b = arena.alloc<float>(rows * cols);
            q.parallel_for(sycl::nd_range<1>(rows * cols * 128, 128), [=](sycl::nd_item<1> it) {
                project_coefficients(it, norm, weights, a, int(it.get_group(0)), cols);
            });
            router_inputs(q, norm, weights, b, pack, rows);
            equal(a, b, rows * cols);
        }
        expert_rows(q, type == 14, g1, begin, count, dest, tok, rows <= Draft::MaxStep ? nullptr : norm, tmp1, pack, y1,
                    rows);
        equal(y0, y1, m * Width);
        std::printf("Q4_K gate/up with Q%d_K down matches at rows=%d (%d expert groups)\n", type == 14 ? 6 : 4, rows,
                    ng);
    }

    void equal(const float* ref, const float* test, int n) {
        std::vector<float> a(n), b(n);
        q.memcpy(a.data(), ref, n * 4);
        q.memcpy(b.data(), test, n * 4).wait_and_throw();
        if (std::memcmp(a.data(), b.data(), n * 4) ||
            std::any_of(a.begin(), a.end(), [](float x) { return !std::isfinite(x); }))
            throw std::runtime_error("MiniCPM-o decode mismatch");
    }

    void dense(int type, int cols) {
        constexpr int rows = 8, out = 520;
        const int size = type == 14 ? 210 : 144;
        std::vector<uint8_t> source(out * cols / 256 * size);
        for (auto& x : source) x = uint8_t(random());
        for (size_t i = 0; i < source.size(); i += size) {
            const Half d(sample() * .0005f), m(sample() * .0002f);
            if (type == 14)
                std::memcpy(source.data() + i + 208, &d, 2);
            else {
                std::memcpy(source.data() + i, &d, 2);
                std::memcpy(source.data() + i + 2, &m, 2);
            }
        }
        auto *ref = put(source), *w = put(source);
        if (type == 14) pack_q6_rows(q, w, out);
        Matrix weight{w, nullptr, type, cols, out};
        std::vector<float> input(rows * cols);
        for (auto& x : input) x = sample();
        auto* act = arena.alloc<uint8_t>(k::native_q8_1_bytes(cols, rows));
        k::quantize_q8_1_rows(put(input), rows, cols, act, &q);
        auto* x = arena.alloc<float>(rows * out);
        auto* y = arena.alloc<float>(rows * out);
        for (int n = 1; n <= rows; n++) {
            q.memset(x, 0x34, n * out * 4);
            q.memset(y, 0xe1, n * out * 4);
            if (type == 14)
                k::native_q6_k_mmvq(ref, act, x, cols, out, n, &q);
            else
                k::native_q4_k_mmvq(ref, act, x, cols, out, n, &q);
            dense_rows(q, weight, act, y, n);
            equal(x, y, n * out);
        }
        std::printf("Q%d_K projections match at K=%d and rows 1..8\n", type == 14 ? 6 : 4, cols);
    }

    void inputs(bool recurrent, bool mixed) {
        constexpr int rows = 8;
        auto matrix = [&](int width, bool six) {
            const int stride = six ? 210 : 144;
            std::vector<uint8_t> bytes(size_t(width) * Width / 256 * stride);
            for (size_t o = 0; o < bytes.size(); o += stride) {
                for (int j = 0; j < stride; j++) bytes[o + j] = uint8_t(random());
                const Half d(sample() * .0001f), m(sample() * .0001f);
                std::memcpy(bytes.data() + o + (six ? 208 : 0), &d, 2);
                if (!six) std::memcpy(bytes.data() + o + 2, &m, 2);
            }
            auto* w = put(bytes);
            if (six) pack_q6_rows(q, w, width);
            return Matrix{w, nullptr, six ? 14 : 12, Width, width};
        };
        auto floats = [&](int n) {
            std::vector<float> v(n);
            for (auto& x : v) x = sample();
            return put(v);
        };
        Workspace w{};
        Layer l{};
        constexpr int ab = ValueHeads * 2;
        w.h = floats(rows * Width);
        w.activation = arena.alloc<uint8_t>(k::native_q8_1_bytes(Width, rows));
        k::quantize_q8_1_rows(w.h, rows, Width, w.activation, &q);
        auto* tmp = arena.alloc<float>(rows * Channels);
        l.qkv = matrix(Channels, recurrent && mixed);
        w.qkv = arena.alloc<float>(rows * Channels);
        if (recurrent) {
            l.z = matrix(StateWidth, false);
            l.ab = floats(ab * Width);
            w.ab = arena.alloc<float>(rows * ab);
            w.z = arena.alloc<float>(rows * StateWidth);
        } else {
            l.key_norm = floats(Dim);
            l.k = matrix(KVHeads * Dim, false);
            l.v = matrix(KVHeads * Dim, mixed);
            w.keys = arena.alloc<float>(rows * KVHeads * Dim);
            w.values = arena.alloc<float>(rows * KVHeads * Dim);
        }
        for (int n = rows; n > 0; --n) {
            auto check = [&](const Matrix& m, const float* out) {
                dense_rows(q, m, w.activation, tmp, n);
                equal(tmp, out, n * m.out);
            };
            input_rows(q, l, w, n);
            check(l.qkv, w.qkv);
            if (recurrent) {
                check(l.z, w.z);
                const auto* weights = l.ab;
                auto* x = w.h;
                q.parallel_for(sycl::nd_range<1>(n * ab * 128, 128), [=](sycl::nd_item<1> it) {
                    project_coefficients(it, x, weights, tmp, int(it.get_group(0)), ab);
                });
                equal(tmp, w.ab, n * ab);
            } else {
                check(l.k, w.keys);
                check(l.v, w.values);
            }
        }
        std::printf("Fused %s inputs match with %s weights at rows 1..8\n", recurrent ? "GDN" : "GQA",
                    mixed ? "Q4_K/Q6_K" : "Q4_K");
    }

    void gqa(int rows, int begin) {
        const int cap = (begin + rows + 5 + 127) & ~127;
        std::vector<float> query(rows * QHeads * Dim * 2), key(rows * KVHeads * Dim), value(key.size());
        std::vector<float> qnorm(Dim), knorm(Dim), out(rows * QHeads * Dim);
        std::vector<Position> position;
        for (int i = 0; i < rows; ++i) position.push_back({begin + i, begin + i / 7, begin + i % 7});
        for (auto* a : {&query, &key, &value, &qnorm, &knorm})
            for (float& x : *a) x = sample();
        std::vector<Half> kc(cap * KVHeads * Dim), vc(kc.size());
        for (auto* a : {&kc, &vc})
            for (auto& x : *a) x = Half(sample());

        Workspace w{};
        State s{};
        Layer l{};
        l.norm = put(qnorm);
        l.key_norm = put(knorm);
        w.qkv = put(query);
        w.keys = put(key);
        w.values = put(value);
        w.positions = put(position);
        s.keys = put(kc);
        s.values = put(vc);
        w.z = arena.alloc<float>(out.size());
        w.mix = arena.alloc<float>(out.size());
        w.input = arena.alloc<Half>(out.size());
        w.partial = arena.alloc<float>(size_t(rows) * QHeads * ((cap + KeyTile - 1) / KeyTile) * (Dim + 2));
        attention(q, w, l, s, rows, begin, cap);
        if (rows <= Draft::MaxStep) {
            q.memcpy(out.data(), w.mix, out.size() * sizeof(float)).wait_and_throw();
        } else {
            std::vector<Half> panel(out.size());
            q.memcpy(panel.data(), w.input, panel.size() * sizeof(Half)).wait_and_throw();
            std::copy(panel.begin(), panel.end(), out.begin());
        }

        if (rows > 1 && rows <= Draft::MaxStep) {
            auto* single = arena.alloc<float>(rows * StateWidth);
            for (int r = 0; r < rows; r++) {
                decode_heads(q, w.qkv + 2 * r * StateWidth, w.z + r * StateWidth, s.keys, s.values,
                             single + r * StateWidth, w.partial, 1, begin + r, cap, false);
            }
            equal(w.mix, single, rows * StateWidth);
            if (begin >= LongKeys) {
                prepare_keys(q, s, begin, cap);
                attention(q, w, l, s, rows, begin, cap);
                equal(w.mix, single, rows * StateWidth);
            }
        }
        using HeadVector = std::array<double, Dim>;
        auto rotate = [](const float* v, const std::vector<float>& norm, Position pos) {
            HeadVector h{};
            double square = 0;
            for (int i = 0; i < Dim; ++i) square += double(v[i]) * v[i];
            const double scale = 1 / std::sqrt(square / Dim + Epsilon);
            for (int i = 0; i < Dim; ++i) h[i] = v[i] * scale * norm[i];
            for (int i = 0; i < Rot / 2; ++i) {
                const int t = i % 3 == 1 ? pos.y : i % 3 == 2 ? pos.x : pos.t;
                const double a = t * std::pow(double(Theta), -2.0 * i / Rot);
                const double x = h[i], y = h[i + Rot / 2];
                h[i] = x * std::cos(a) - y * std::sin(a);
                h[i + Rot / 2] = x * std::sin(a) + y * std::cos(a);
            }
            return h;
        };
        for (int i = 0; i < rows; ++i) {
            for (int head = 0; head < KVHeads; ++head) {
                const int m = (i * KVHeads + head) * Dim;
                const int n = (head * cap + begin + i) * Dim;
                auto k = rotate(key.data() + m, knorm, position[i]);
                for (int j = 0; j < Dim; ++j) {
                    kc[n + j] = Half(float(k[j]));
                    vc[n + j] = Half(value[m + j]);
                }
            }
        }
        double sum = 0, err = 0, peak = 0;
        for (int i = 0; i < rows; ++i) {
            for (int head = 0; head < QHeads; ++head) {
                const int first = (i * QHeads + head) * Dim;
                const int base = (head / (QHeads / KVHeads)) * cap * Dim;
                auto x = rotate(query.data() + 2 * first, qnorm, position[i]);
                double den = 0;
                HeadVector v{};
                for (int k = 0; k <= begin + i; ++k) {
                    double dot = 0;
                    for (int j = 0; j < Dim; ++j) dot += x[j] * float(kc[base + k * Dim + j]);
                    const double a = std::exp(dot / std::sqrt(double(Dim)));
                    den += a;
                    for (int j = 0; j < Dim; ++j) v[j] += a * float(vc[base + k * Dim + j]);
                }
                for (int j = 0; j < Dim; ++j) {
                    const double ref = v[j] / den / (1 + std::exp(-double(query[2 * first + Dim + j])));
                    const double delta = out[first + j] - ref;
                    peak = std::max(peak, std::abs(delta));
                    sum += ref * ref;
                    err += delta * delta;
                }
            }
        }
        const double relative = std::sqrt(err / sum);
        std::printf("GQA rows=%d prefix=%d relL2=%.6g peak=%.6g\n", rows, begin, relative, peak);
        if (!(relative < 0.001 && peak < 0.001)) throw std::runtime_error("GQA reference mismatch");
    }

#ifdef STRATA_MINICPMO_TLA
    void panels(int tile) {
        using namespace strata::prefill::bmg_direct;
        constexpr int gu = Width * Hidden / 256 * 144;
        constexpr int d = Width * Hidden / 256 * 210;
        std::vector<uint8_t> data(2 * gu + d);
        for (auto& x : data) x = random();
        auto scale = [&](int offset, float v) {
            const Half val = v;
            std::memcpy(data.data() + offset, &val, sizeof(val));
        };
        for (int n = 0; n < 2 * gu; n += 144) {
            scale(n, sample() * .0002f);
            scale(n + 2, sample() * .0001f);
        }
        for (int n = 2 * gu; n < int(data.size()); n += 210) scale(n + 208, sample() * .00004f);
        const auto* blob = put(data);
        std::vector<ExpertTile> tiles;
        std::vector<Expert> experts;
        size_t rows = 0;
        for (int size : {1, 7, 9, 31, 32, 33, 63, 64, 65, 127}) {
            std::vector<Half> x(size * Width);
            for (auto& val : x) val = sample();
            for (int r = 0; r < size; r += tile) tiles.push_back({int(experts.size()), r});
            experts.push_back(
                {reinterpret_cast<uint16_t*>(put(x)), blob, blob + gu, blob + 2 * gu, nullptr, nullptr, size});
            rows += size;
        }
        auto* mid = arena.alloc<uint16_t>(rows * Hidden);
        auto* out = arena.alloc<float>(rows * Width);
        size_t start = 0;
        for (auto& e : experts) {
            e.hidden = mid + start * Hidden;
            e.output = out + start * Width;
            start += e.rows;
        }
        const int n = int(tiles.size());
        DeviceBatch plan{put(experts), put(tiles), put(std::vector<int>{n}), n + 1, tile};
        auto equal = [&](void* target, size_t bytes, auto control, auto candidate) {
            std::vector<uint8_t> a(bytes), b(bytes);
            q.memset(target, 0x3f, bytes);
            control(q, plan);
            q.memcpy(a.data(), target, bytes).wait_and_throw();
            q.memset(target, 0x9c, bytes);
            candidate(q, plan);
            q.memcpy(b.data(), target, bytes).wait_and_throw();
            if (a != b) throw std::runtime_error("Packed expert output mismatch");
        };
        equal(mid, rows * Hidden * 2, [](auto& q, const auto& p) { gate_qwen4_k(q, p, 12); }, gate_up);
        std::vector<uint8_t> compact(d);
        pack_down(compact.data(), data.data() + 2 * gu);
        auto* packed = put(compact);
        for (auto& e : experts) e.down = packed;
        DeviceBatch down = plan;
        down.experts = put(experts);
        equal(
            out, rows * Width * 4, [](auto& q, const auto& p) { down_qwen4_k(q, p, 14); },
            [down](auto& q, const auto&) { down_q6(q, down); });
        std::printf("Q4_K gate/up and Q6_K down match, rows=%zu tile=%d\n", rows, tile);
    }
#endif
};
} // namespace

int main() try {
    using namespace strata;
    draft_history();
    for (auto& dev : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (intel_gpu_gen(dev) != IntelGpuGen::Battlemage || intel_gpu_xe3(dev)) continue;
        sycl::queue q(dev, sycl::property::queue::in_order{});
        Test(q).draft_packing();
        Test(q).routing();
        for (bool recurrent : {true, false})
            for (bool mixed : {true, false}) Test(q).inputs(recurrent, mixed);
        for (int type : {12, 14}) {
            Test(q).dense(type, Width);
            for (int rows : {1, 2, 3, 8, 9}) Test(q).routed(type, rows);
        }
        Test(q).dense(12, StateWidth);
        Test(q).gqa(1, 0);
        Test(q).gqa(1, 128);
        Test(q).gqa(1, 32768);
        Test(q).gqa(6, 8190);
        Test(q).gqa(4, 32767);
        Test(q).gqa(3, 8192);
        Test(q).gqa(256, 0);
        Test(q).gqa(256, 256);
        Test(q).gqa(8, 126);
        Test(q).gqa(9, 127);
        Test(q).gqa(257, 15);
#ifdef STRATA_MINICPMO_TLA
        Test(q).panels(32);
        Test(q).panels(64);
#endif
        return 0;
    }
    return 77;
} catch (const std::exception& e) {
    std::fprintf(stderr, "MiniCPM-o parity failed: %s\n", e.what());
    return 1;
}
