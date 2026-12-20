#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_kvarn.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_ext_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace strata::kernels;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::exit(1); \
} } while (false)
#define CUDA(call) do { const auto error = (call); if (error != cudaSuccess) { \
    std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #call, cudaGetErrorString(error)); std::exit(1); \
} } while (false)

namespace {

constexpr int D = 256, Q = 16 * D, KV = 2 * D, MaxCap = 2051;
constexpr uint16_t Poison = 0x7e00;
constexpr int Batch = 16;

KvExtPromptResult expected_prompt(bool has_tc) {
    const char* env = std::getenv("STRATA_PROMPT_ATTN_Q4");
    if (env && std::strcmp(env, "0") == 0) return KvExtPromptResult::Disabled;
    return has_tc ? KvExtPromptResult::Launched : KvExtPromptResult::Unsupported;
}

std::string format_name(KvExtFormat format) {
    constexpr const char* widths[] = {"kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn7", "kvarn8"};
    const auto id = static_cast<uint32_t>(format);
    const auto k_bits = kv_ext_kvarn_k_bits(id), v_bits = kv_ext_kvarn_v_bits(id);
    if (k_bits) {
        if (k_bits == v_bits) return widths[k_bits - 2];
        return std::string(widths[k_bits - 2]) + "/" + widths[v_bits - 2];
    }
    switch (format) {
        case KvExtFormat::Q4_0: return "q4_0";
        case KvExtFormat::Int8: return "int8";
        case KvExtFormat::Fp8: return "fp8";
        case KvExtFormat::K8V4: return "k8v4";
        default: return "invalid";
    }
}

template<class T>
struct Device {
    T* ptr = nullptr;
    size_t capacity;
    explicit Device(size_t count) : capacity(count) { CUDA(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Device() { CUDA(cudaFree(ptr)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const T* src, size_t n) {
        CHECK(n <= capacity);
        CUDA(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void put(const T& value) { put(&value, 1); }
    void put(const std::vector<T>& src) { if (!src.empty()) put(src.data(), src.size()); }
    void get(T* dest, size_t n) const {
        CHECK(n <= capacity);
        CUDA(cudaMemcpy(dest, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    T get() const { T value{}; get(&value, 1); return value; }
};

struct Stats {
    double abs = 0, rel = 0;
    void check(float got, double ref, bool tc) {
        const double diff = std::abs(got - ref);
        CHECK(std::isfinite(got) && std::isfinite(ref));
        if (diff > (tc ? 5e-4 : 2e-5) + (tc ? 2e-3 : 2e-4) * std::max(1., std::abs(ref))) {
            std::fprintf(stderr, "%s got %.9g ref %.12g abs %.12g\n", tc ? "TC" : "SIMT", got, ref, diff);
            std::exit(1);
        }
        abs = std::max(abs, diff);
        if (ref != 0) rel = std::max(rel, diff / std::abs(ref));
    }
};

uint32_t hash(uint32_t n) {
    n ^= n >> 16;
    n *= 0x7feb352d;
    n ^= n >> 15;
    return n;
}

void fill_record(uint8_t* record, int bits, uint32_t seed, bool valid) {
    const auto layout = kvarn_record_layout(128, 128, bits);
    if (valid) {
        for (uint32_t i = 0; i < layout.scale_offset; ++i) record[i] = static_cast<uint8_t>(hash(seed + i));
    }
    for (int i = 0; i < 128; ++i) {
        const float step = (.09f + (hash(seed - i) % 37) * .0012f) * (15.f / ((1u << bits) - 1));
        const uint16_t scale = valid ? f16_from_f32(step) : Poison;
        const uint16_t zp = valid ? f16_from_f32(-.45f * ((1u << bits) - 1) * f32_from_f16(scale)) : Poison;
        const uint16_t other = valid ? f16_from_f32(.64f + (hash(seed + i * 93) % 83) * .0091f) : Poison;
        std::memcpy(record + layout.scale_offset + 2 * i, &scale, sizeof(scale));
        std::memcpy(record + layout.zp_offset + 2 * i, &zp, sizeof(zp));
        std::memcpy(record + layout.other_offset + 2 * i, &other, sizeof(other));
    }
}

uint16_t exact_bits(int pos, int feature, int plane) {
    return f16_from_f32((static_cast<int>(hash(pos * KV + feature + plane * 154819) % 373) - 186) * .0071f);
}

struct Fixture {
    const QsaShapes shapes = qsa_real_shapes();
    const int context, max_q;
    const bool retain_oracle;
    KvExtFormat format{};
    int k_bits = 0, v_bits = 0;
    int tail = 0, pos0 = 0, rows = 0, ring_rows = 0, valid_from = 0, sealed = 0;
    Device<KvExtState> status{1};
    Device<KvExtDesc> desc{1};
    Device<KvExtQuerySrc> src{1};
    Device<QsaAttnPools> pools{1};
    Device<int32_t> page, map, step, ids;
    Device<float> q, simt, tc, scratch;
    struct Plane {
        Device<uint8_t> dr;
        Device<uint16_t> dt, dc, dscale;
        Device<block_q4_0> dq4;
        Device<int8_t> dbyte;
        std::vector<uint8_t> records;
        std::vector<block_q4_0> packed;
        std::vector<int8_t> bytes;
        std::vector<uint16_t> scales;
        Plane(int context, int max_q)
            : dr(size_t{4} * ((context + 127) / 128) * kv_ext_kvarn_record_bytes(8)), dt(4096 * KV),
              dc(max_q * KV), dscale(padded_rows(context) * 8), dq4(padded_rows(context) * 16),
              dbyte(padded_rows(context) * KV) {}

        // Reversed page tables can place low positions on the final physical page.
        static int padded_rows(int context) { return (context + 3) & ~3; }
    };
    Plane k, v;
    std::vector<int32_t> pages, remap, steps, selected;
    std::vector<float> query, got_simt, got_tc;
    KvExtQuerySrc binding{};
    KvExtState state{};
    QsaAttnPools legacy{};

    Fixture(int context_, int max_q_, bool keep_oracle = true)
        : context(context_), max_q(max_q_), retain_oracle(keep_oracle), page((context + 3) / 4), map(max_q), step(max_q * 4),
          ids(max_q * MaxCap), q(max_q * Q), simt(max_q * Q), tc(max_q * Q),
          scratch(Batch * qsa_ext_decode_attn_scratch_floats(MaxCap, 16)),
          k(context, max_q), v(context, max_q) {}

    int seal_at(int end) const { return 128 * (std::max(0, end - tail) / 128); }

    void prepare(KvExtFormat fmt, int t, int base, int count, bool tree = false, bool production = false) {
        format = fmt; tail = t; pos0 = base; rows = count;
        CHECK(pos0 + rows <= context && rows <= max_q);
        const auto id = static_cast<uint32_t>(format);
        k_bits = kv_ext_kvarn_k_bits(id);
        v_bits = kv_ext_kvarn_v_bits(id);
        const bool kvarn = k_bits != 0;
        ring_rows = static_cast<int>(kv_ext_ring_capacity(tail, 128, kvarn ? 128 : 0));
        valid_from = !ring_rows ? base : std::min(base, kvarn ? seal_at(std::max(0, base - 128)) : std::max(0, base - tail - 128));
        sealed = kvarn ? seal_at(base + count) : 0;
        pages.resize((context + 3) / 4);
        std::iota(pages.rbegin(), pages.rend(), 0);
        page.put(pages);
        remap.resize(rows);
        for (int i = 0; i < rows; ++i) remap[i] = tree ? rows - 1 - i : i;
        map.put(remap);

        for (int side = 0; side < 2; ++side) {
            Plane& p = side ? v : k;
            auto exact = [&](Device<uint16_t>& out, int capacity, int first, int last, auto physical) {
                std::vector<uint16_t> h(static_cast<size_t>(capacity) * KV, Poison);
                for (int pos = first; pos < last; ++pos)
                    for (int f = 0; f < KV; ++f) h[physical(pos) * KV + f] = exact_bits(pos, f, side);
                out.put(h);
            };
            exact(p.dt, ring_rows, valid_from, base,
                  [&](int pos) { return pos & (ring_rows - 1); });
            exact(p.dc, max_q, base, base + rows, [&](int pos) { return remap[pos - base]; });
            if (kvarn) {
                const int bits = side ? v_bits : k_bits;
                const size_t stride = kv_ext_kvarn_record_bytes(bits);
                const int count = 4 * ((context + 127) / 128);
                p.records.assign(count * stride, 0);
                for (int i = 0; i < count; ++i) {
                    fill_record(p.records.data() + i * stride, bits, i * 34031 + side * 78571,
                                i < sealed / 128 * 4);
                }
                p.dr.put(p.records);
                if (!retain_oracle) std::vector<uint8_t>().swap(p.records);
            } else if (production) {
                continue;
            } else if (format == KvExtFormat::Q4_0 || (side && format == KvExtFormat::K8V4)) {
                p.packed.resize(p.dq4.capacity);
                for (size_t i = 0; i < p.packed.size(); ++i) {
                    auto& b = p.packed[i];
                    b.d = f16_from_f32((i % 2 ? -1.f : 1.f) * (.05f + .0129f * (i % 9)));
                    for (int j = 0; j < 16; ++j)
                        b.qs[j] = static_cast<uint8_t>(hash(static_cast<uint32_t>(17 * i + j + side * 93)));
                }
                p.dq4.put(p.packed);
                if (!retain_oracle) std::vector<block_q4_0>().swap(p.packed);
            } else {
                p.scales.resize(p.dscale.capacity);
                p.bytes.resize(p.dbyte.capacity);
                for (size_t i = 0; i < p.scales.size(); ++i) p.scales[i] = f16_from_f32(.007f + .0007f * (i % 5));
                for (size_t i = 0; i < p.bytes.size(); ++i) {
                    const uint32_t h = hash(static_cast<uint32_t>(i) + side * 813);
                    p.bytes[i] = format == KvExtFormat::Fp8 ? static_cast<int8_t>((h % 127) | (h >> 8 & 128))
                                                          : static_cast<int8_t>(static_cast<int>(h % 239) - 119);
                }
                p.dbyte.put(p.bytes);
                p.dscale.put(p.scales);
                if (!retain_oracle) {
                    std::vector<int8_t>().swap(p.bytes);
                    std::vector<uint16_t>().swap(p.scales);
                }
            }
        }
        legacy = {};
        legacy.page_table = page.ptr;
        legacy.k_q = k.dbyte.ptr; legacy.v_q = v.dbyte.ptr;
        legacy.k_scale = k.dscale.ptr; legacy.v_scale = v.dscale.ptr;
        legacy.k_q4 = reinterpret_cast<uint8_t*>(k.dq4.ptr);
        legacy.v_q4 = reinterpret_cast<uint8_t*>(v.dq4.ptr);
        pools.put(legacy);
        KvExtDesc d{};
        d.k_records = k.dr.ptr; d.v_records = v.dr.ptr;
        d.k_ring = k.dt.ptr; d.v_ring = v.dt.ptr;
        d.state = status.ptr; d.legacy_pools = pools.ptr; d.max_context = context;
        d.ring_mask = ring_rows - 1; d.tail_tokens = tail;
        d.format = static_cast<uint32_t>(format); d.abi_version = kv_ext_abi_version;
        d.record_bytes = kv_ext_kvarn_record_bytes(k_bits);
        desc.put(d);
        state = {static_cast<uint32_t>(base), static_cast<uint32_t>(kvarn ? seal_at(base) : 0),
                 static_cast<uint32_t>(valid_from), 5, static_cast<uint32_t>(base + count),
                 static_cast<uint32_t>(sealed), 0, 0};
        status.put(state);
        binding = {desc.ptr, k.dc.ptr, v.dc.ptr, step.ptr, tree ? map.ptr : nullptr,
                   static_cast<uint32_t>(base), static_cast<uint32_t>(count), nullptr, state.epoch, 0};
        src.put(binding);
    }

    float value(int side, int position, int qp, int d) const {
        const Plane& p = side ? v : k;
        const int bits = side ? v_bits : k_bits;
        if (position >= (bits ? seal_at(qp) : qp + 1 - tail))
            return f32_from_f16(exact_bits(position, d, side));
        if (bits) {
            const auto layout = kvarn_record_layout(128, 128, bits);
            const int g = position % 128, f = d % 128;
            const size_t index = (position / 128) * 4 + d / 128;
            const auto* r = p.records.data() + index * layout.bytes;
            const int i = side ? g : f, j = side ? f : g;
            const int bit = (g * 128 + f) * bits;
            int code = 0;
            for (int b = 0; b < bits; ++b)
                code |= ((r[(bit + b) / 8] >> ((bit + b) % 8)) & 1) << b;
            const auto half_at = [r](size_t offset, int k) {
                uint16_t h;
                std::memcpy(&h, r + offset + 2 * k, sizeof(h));
                return f32_from_f16(h);
            };
            return (code * half_at(layout.scale_offset, i) + half_at(layout.zp_offset, i)) *
                   half_at(layout.other_offset, j);
        }
        const int row = (pages[position / 4] * 2 + d / D) * 4 + position % 4;
        d %= D;
        if (format == KvExtFormat::Q4_0 || (side && format == KvExtFormat::K8V4)) {
            const auto& b = p.packed[row * 8 + d / 32];
            return (((b.qs[d % 16] >> ((d % 32) / 16 * 4)) & 15) - 8) * f32_from_f16(b.d);
        }
        const int8_t c = p.bytes[row * D + d];
        float code = c;
        if (format == KvExtFormat::Fp8) {
            const unsigned bits = static_cast<uint8_t>(c), exponent = (bits >> 3) & 15, mantissa = bits & 7;
            code = exponent ? std::ldexp(float(8 + mantissa), int(exponent) - 10) : std::ldexp(float(mantissa), -9);
            if (bits & 128) code = -code;
        }
        return code * f32_from_f16(p.scales[row * 4 + d / 64]);
    }

    void selections(const std::vector<int>& positions, int cap, int width, bool rearranged) {
        const int n = static_cast<int>(positions.size());
        CHECK(n <= max_q && width <= cap);
        steps.resize(n * 4);
        selected.assign(n * cap, std::numeric_limits<int32_t>::max());
        query.resize(n * Q);
        for (int i = 0; i < n; ++i) {
            const int pos = positions[i];
            steps[i * 4] = pos;
            steps[i * 4 + 3] = width;
            const int full = pos / 4;
            for (int c = 0; c < width; ++c) {
                const int group = c / 4;
                selected[i * cap + c] = c == width - 1 ? pos
                    : rearranged && c % 7 == 1 ? pos + 1
                    : (rearranged && c % 7 == 0) || group >= full ? -1
                    : (rearranged ? full - group - 1 : group) * 4 + c % 4;
            }
        }
        for (size_t i = 0; i < query.size(); ++i)
            query[i] = (static_cast<int>(hash(static_cast<uint32_t>(i) + 431) % 769) - 384) * .00231f;
        step.put(steps); ids.put(selected); q.put(query);
    }

    void check_oracle(int row, int cap, const float* output, bool tc_round, Stats& stats) const {
        const int qp = steps[row * 4];
        std::vector<float> keys, values;
        for (int c = 0; c < steps[row * 4 + 3]; ++c) {
            const int pos = selected[row * cap + c];
            if (pos < 0 || pos > qp) continue;
            for (int d = 0; d < KV; ++d) {
                const float kf = value(0, pos, qp, d), vf = value(1, pos, qp, d);
                keys.push_back(tc_round ? f32_from_f16(f16_from_f32(kf)) : kf);
                values.push_back(tc_round ? f32_from_f16(f16_from_f32(vf)) : vf);
            }
        }
        const size_t cells = keys.size() / KV;
        std::vector<double> logits(cells);
        for (int h = 0; h < 16; ++h) {
            const int start = (h / 8) * D;
            const float* qh = query.data() + row * Q + h * D;
            double m = -std::numeric_limits<double>::infinity();
            for (size_t c = 0; c < cells; ++c) {
                double dot = 0;
                for (int d = 0; d < D; ++d) dot += double(qh[d]) * keys[c * KV + start + d];
                logits[c] = dot / 16;
                m = std::max(m, logits[c]);
            }
            std::array<double, D> u{};
            double l = 0;
            for (size_t c = 0; c < cells; ++c) {
                const double w = std::exp(logits[c] - m);
                l += w;
                for (int d = 0; d < D; ++d) u[d] += w * values[c * KV + start + d];
            }
            for (int d = 0; d < D; ++d) {
                const float got = output[h * D + d];
                const double ref = l ? u[d] / l : 0;
                if (!std::isfinite(got) || !std::isfinite(ref)) {
                    std::fprintf(stderr, "%s %s T=%d base=%d pos=%d row=%d cap=%d head=%d feature=%d got=%g ref=%g\n",
                                 format_name(format).c_str(), tc_round ? "TC" : "SIMT", tail, pos0, qp, row, cap, h, d, got, ref);
                }
                stats.check(got, ref, tc_round);
            }
        }
    }

    void compare(int n, int cap, bool has_tc, Stats& sm, Stats& mma, bool serial = false,
                 bool device_dispatch = false) {
        src.put(binding);
        const auto result = device_dispatch
            ? qsa_ext_prompt_batch(q.ptr, src.ptr, ids.ptr, cap, shapes, tc.ptr, n, nullptr)
            : qsa_ext_prompt_batch(q.ptr, src.ptr, ids.ptr, cap, shapes, tc.ptr, n, nullptr, format);
        CHECK(result == expected_prompt(has_tc));
        if (has_tc) {
            got_tc.resize(n * Q);
            tc.get(got_tc.data(), got_tc.size());
            CHECK(status.get().status == 0);
        }
        for (int first = 0; first < n; first += Batch) {
            auto b = binding;
            b.step += first * 4;
            src.put(b);
            const int count = std::min(Batch, n - first);
            if (serial) {
                CHECK(format == KvExtFormat::Kvarn4 && !binding.pos_to_cur_row);
                for (int i = 0; i < count; ++i) {
                    const int query_row = first + i, pos = pos0 + query_row;
                    auto single = binding;
                    single.step += query_row * 4;
                    single.k_cur += query_row * KV;
                    single.v_cur += query_row * KV;
                    single.pos0 = pos;
                    single.current_rows = 1;
                    auto serial_state = state;
                    serial_state.committed_end = pos;
                    serial_state.pending_end = pos + 1;
                    serial_state.sealed_until = seal_at(pos);
                    serial_state.pending_sealed_until = seal_at(pos + 1);
                    serial_state.tail_valid_from = std::min(pos, seal_at(pos - 128));
                    status.put(serial_state);
                    src.put(single);
                    qsa_ext_decode_step(q.ptr + query_row * Q, src.ptr, ids.ptr + query_row * cap,
                                        cap, shapes, simt.ptr + query_row * Q, scratch.ptr, nullptr, format);
                    CHECK(status.get().status == 0);
                    const int slot = (pos & (ring_rows - 1)) * KV;
                    CUDA(cudaMemcpy(k.dt.ptr + slot, single.k_cur, KV * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
                    CUDA(cudaMemcpy(v.dt.ptr + slot, single.v_cur, KV * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
                }
            } else if (device_dispatch) {
                qsa_ext_decode_batch(q.ptr + first * Q, src.ptr, ids.ptr + first * cap, cap, shapes,
                                     simt.ptr + first * Q, scratch.ptr, count, nullptr);
            } else {
                qsa_ext_decode_batch(q.ptr + first * Q, src.ptr, ids.ptr + first * cap, cap, shapes,
                                     simt.ptr + first * Q, scratch.ptr, count, nullptr, format);
            }
        }
        src.put(binding);
        CHECK(status.get().status == 0);
        got_simt.resize(n * Q);
        simt.get(got_simt.data(), got_simt.size());
        for (int i = 0; i < n; ++i) {
            check_oracle(i, cap, got_simt.data() + i * Q, false, sm);
            if (has_tc) check_oracle(i, cap, got_tc.data() + i * Q, true, mma);
        }
    }
};

void production_writer_parity(bool has_tc) {
    constexpr int body = 19, tail = 8, rows = 2, cap = 65, base = body + tail - 1, context = 32;
    Fixture f(context, rows);
    std::array<std::vector<float>, 2> input;
    for (int side = 0; side < 2; ++side) {
        input[side].resize(context * KV);
        for (int pos = 0; pos < context; ++pos)
            for (int d = 0; d < KV; ++d)
                input[side][pos * KV + d] = f32_from_f16(exact_bits(pos, d, side));
    }
    Device<float> k_input(input[0].size()), v_input(input[1].size());
    k_input.put(input[0]); v_input.put(input[1]);
    std::vector<int32_t> steps(context * kStepCount);
    for (int pos = 0; pos < context; ++pos) steps[pos * kStepCount + kStepPos] = pos;
    Device<int32_t> append_steps(steps.size());
    append_steps.put(steps);
    const bool previous_fp8 = kv_fp8_enabled();
    CHECK(kKvFp8Built);
    for (const auto fmt : {KvExtFormat::Q4_0, KvExtFormat::Int8, KvExtFormat::Fp8, KvExtFormat::K8V4}) {
        const bool q4 = fmt == KvExtFormat::Q4_0, hybrid = fmt == KvExtFormat::K8V4;
        f.prepare(fmt, tail, base, rows, false, true);
        kv_set_fp8(fmt == KvExtFormat::Fp8);
        auto* k4 = reinterpret_cast<uint8_t*>(f.k.dq4.ptr);
        auto* v4 = reinterpret_cast<uint8_t*>(f.v.dq4.ptr);
        QsaAttnPools pools;
        pools.page_table = f.page.ptr;
        if (q4) pools.k_q4 = k4;
        else { pools.k_q = f.k.dbyte.ptr; pools.k_scale = f.k.dscale.ptr; }
        if (q4 || hybrid) pools.v_q4 = v4;
        else { pools.v_q = f.v.dbyte.ptr; pools.v_scale = f.v.dscale.ptr; }
        f.pools.put(pools);
        // Inputs are in the stored basis, after any model-side rotation.
        if (!q4)
            kv_append_q8_steps(f.k.dbyte.ptr, hybrid ? f.k.dbyte.ptr : f.v.dbyte.ptr,
                               f.k.dscale.ptr, hybrid ? f.k.dscale.ptr : f.v.dscale.ptr, f.page.ptr,
                               append_steps.ptr, kStepCount, k_input.ptr, hybrid ? k_input.ptr : v_input.ptr,
                               KV, context, f.shapes, nullptr, nullptr);
        if (q4 || hybrid)
            kv_append_q4_steps(hybrid ? v4 : k4, v4, f.page.ptr, append_steps.ptr,
                               kStepCount, context, hybrid ? v_input.ptr : k_input.ptr, v_input.ptr,
                               f.shapes, nullptr);
        for (int side = 0; side < 2; ++side) {
            auto& p = side ? f.v : f.k;
            const bool packed = q4 || (side && hybrid);
            if (packed) {
                p.packed.resize(p.dq4.capacity);
                p.dq4.get(p.packed.data(), p.packed.size());
            } else {
                p.bytes.resize(p.dbyte.capacity);
                p.scales.resize(p.dscale.capacity);
                p.dbyte.get(p.bytes.data(), p.bytes.size());
                p.dscale.get(p.scales.data(), p.scales.size());
            }
            // Verify that the independently decoded physical layout still
            // represents the input. A relocated row or scale fails here even
            // if both attention paths happen to interpret it the same way.
            // Q4_0's signed range is asymmetric, so saturation can cost a
            // full quantization step at one end of a group.
            const float tolerance = packed ? .166f : fmt == KvExtFormat::Fp8 ? .07f : .006f;
            for (int pos = 0; pos < body; ++pos)
                for (int d = 0; d < KV; ++d) {
                    const float actual = f.value(side, pos, base, d), expected = input[side][pos * KV + d];
                    if (!(std::abs(actual - expected) <= tolerance)) {
                        std::fprintf(stderr, "production writer %s side=%d pos=%d feature=%d got=%g input=%g\n",
                                     format_name(fmt).c_str(), side, pos, d, actual, expected);
                        std::exit(1);
                    }
                }
        }
        Stats sm, mma;
        f.selections({base, base + 1}, cap, base + 1, false);
        f.compare(rows, cap, has_tc, sm, mma);
        f.compare(rows, cap, has_tc, sm, mma, false, true);
        std::printf("production writer %s explicit + device dispatch SIMT max abs %.12g | TC max abs %.12g\n",
                    format_name(fmt).c_str(), sm.abs, mma.abs);
    }
    kv_set_fp8(previous_fp8);
}

// A six-bit reconstruction of the checkerboard's high code is ~65545,
// even though every input and all three packed metadata fields are finite.
void prompt_narrowing(Fixture& f, bool has_tc) {
    CHECK(qsa_ext_prompt_batch(nullptr, f.src.ptr, f.ids.ptr, 1, f.shapes, f.tc.ptr, 1, nullptr)
          == KvExtPromptResult::Error);
    constexpr int rows = 129;
    const auto fmt = kv_ext_kvarn_format_for_bits(6);
    std::vector<uint16_t> extreme(rows * KV);
    for (int r = 0; r < 128; ++r)
        for (int d = 0; d < KV; ++d)
            extreme[r * KV + d] = f16_from_f32((r + d) % 2 ? -65504.f : 65504.f);
    for (int iterations : {8, 16}) for (bool key : {true, false}) {
        f.prepare(fmt, 0, 0, rows);
        auto desc = f.desc.get();
        desc.iterations = iterations;
        desc.rewind_horizon = 128;
        f.desc.put(desc);
        (key ? f.k.dc : f.v.dc).put(extreme);
        const KvExtAppend append{0, rows, f.state.epoch};
        CUDA(kvarn_seal_eligible_host(f.desc.ptr, append, {f.k.dc.ptr, f.v.dc.ptr}, 2, D, 0, nullptr, fmt));
        CHECK(f.status.get().status == 0);
        f.selections({127, 128}, 1, 1, false);
        f.selected[1] = 0;
        f.ids.put(f.selected);
        // The SIMT path needs no narrowing. With a single cell its output
        // is the reconstructed V itself, even above the largest finite half.
        std::vector<float> output(2 * Q);
        qsa_ext_decode_batch(f.q.ptr, f.src.ptr, f.ids.ptr, 1, f.shapes, f.simt.ptr, f.scratch.ptr, 2, nullptr, fmt);
        f.simt.get(output.data(), output.size());
        CHECK(f.status.get().status == 0);
        CHECK(std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }));
        if (!key) CHECK(output[Q] > 65504.f);
        CHECK(qsa_ext_prompt_batch(f.q.ptr, f.src.ptr, f.ids.ptr, 1, f.shapes, f.tc.ptr, 2, nullptr, fmt)
              == expected_prompt(has_tc));
        if (!has_tc) {
            CHECK(f.status.get().status == 0);
            continue;
        }
        CUDA(kv_ext_publish_host(f.desc.ptr, append, nullptr));
        const auto state = f.status.get();
        CHECK(state.status == static_cast<uint32_t>(KvExtStatus::NonFinite));
        CHECK(state.committed_end == 0 && state.epoch == f.state.epoch);
        f.tc.get(output.data(), output.size());
        CHECK(std::all_of(output.begin(), output.end(), [](float x) { return x == 0.f; }));
    }
}

void visibility_and_replay(Fixture& f, bool has_tc, Stats& sm, Stats& mma) {
    const int cap = 65;
    f.prepare(KvExtFormat::Kvarn4, 0, 127, 2);
    f.selections({127, 128}, cap, 1, false);
    f.selected[0] = f.selected[cap] = 0;
    f.ids.put(f.selected);
    f.compare(2, cap, has_tc, sm, mma);
    for (int h = 0; h < 16; ++h) for (int d = 0; d < D; ++d) {
        const float v = f32_from_f16(exact_bits(0, h / 8 * D + d, 1));
        CHECK(f.got_simt[h * D + d] == v);
        if (has_tc) CHECK(f.got_tc[h * D + d] == v);
    }
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    qsa_ext_decode_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.simt.ptr, f.scratch.ptr, 2, stream);
    if (has_tc) CHECK(qsa_ext_prompt_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.tc.ptr, 2, stream)
                      == KvExtPromptResult::Launched);
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&replay, graph, 0));
    const auto run = [&] {
        CUDA(cudaDeviceSynchronize());
        CUDA(cudaGraphLaunch(replay, stream));
        CUDA(cudaStreamSynchronize(stream));
        f.simt.get(f.got_simt.data(), 2 * Q);
        if (has_tc) f.tc.get(f.got_tc.data(), 2 * Q);
    };
    // Replay the same fixed-cap graph across a seal and then an empty selection.
    for (int qp : {127, 128}) {
        f.steps[0] = qp;
        f.steps[7] = qp == 127 ? 1 : 0;
        f.step.put(f.steps);
        run();
        CHECK(f.status.get().status == 0);
        for (int i = 0; i < 2; ++i) {
            f.check_oracle(i, cap, f.got_simt.data() + i * Q, false, sm);
            if (has_tc) f.check_oracle(i, cap, f.got_tc.data() + i * Q, true, mma);
        }
    }
    const auto valid_desc = f.desc.get();
    const auto check_failure = [&](KvExtStatus failure, const KvExtState& broken, const KvExtDesc& descriptor) {
        const auto verify_zero = [&](const Device<float>& output) {
            std::vector<float> result(2 * Q);
            output.get(result.data(), result.size());
            CHECK(std::all_of(result.begin(), result.end(), [](float x) { return x == 0.0f; }));
            CHECK(f.status.get().status == static_cast<uint32_t>(failure));
        };
        f.desc.put(descriptor);
        f.status.put(broken);
        qsa_ext_decode_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.simt.ptr, f.scratch.ptr, 2, nullptr);
        verify_zero(f.simt);
        if (has_tc) {
            f.status.put(broken);
            CHECK(qsa_ext_prompt_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.tc.ptr, 2, nullptr)
                  == KvExtPromptResult::Launched);
            verify_zero(f.tc);
        }
    };
    for (auto failure : {KvExtStatus::InvalidAppend, KvExtStatus::MissingExact, KvExtStatus::NonFinite}) {
        auto broken = f.state;
        if (failure == KvExtStatus::InvalidAppend) ++broken.epoch;
        if (failure == KvExtStatus::MissingExact) broken.pending_sealed_until = 0;
        if (failure == KvExtStatus::NonFinite) broken.status = static_cast<uint32_t>(failure);
        check_failure(failure, broken, valid_desc);
    }
    auto invalid_desc = valid_desc;
    ++invalid_desc.abi_version;
    check_failure(KvExtStatus::InvalidAppend, f.state, invalid_desc);
    invalid_desc = valid_desc;
    ++invalid_desc.record_bytes;
    check_failure(KvExtStatus::InvalidAppend, f.state, invalid_desc);
    CUDA(cudaGraphExecDestroy(replay));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
}

void selection_boundaries(Fixture& f, bool has_tc, Stats& sm, Stats& mma) {
    // Keep the stride odd and the grid fixed while varying the live width.
    // The first runs cross a record boundary. Include a gap,
    // an empty interior chunk, ring history and remapped current rows.
    constexpr int widths[] = {0, 1, 31, 32, 33, 63, 64, 65, 2048, 2049, 2050, 2051};
    constexpr int n = sizeof(widths) / sizeof(widths[0]);
    f.selections(std::vector<int>(n, f.pos0 + 4), MaxCap, MaxCap, false);
    for (int i = 0; i < n; ++i) {
        f.steps[i * kStepCount + kStepWidth] = widths[i];
        int* row = f.selected.data() + i * MaxCap;
        std::iota(row, row + MaxCap, 120);
        row[9] = -1;
        row[11] = f.pos0 + 5;
        std::fill(row + 64, row + 128, -1);
        for (int j = 0; j < 5 && j < widths[i]; ++j)
            row[widths[i] - 1 - j] = f.pos0 + 3 - j;
    }
    f.step.put(f.steps);
    f.ids.put(f.selected);
    f.compare(n, MaxCap, has_tc, sm, mma);
    if (f.format == KvExtFormat::Kvarn4) {
        // Device dispatch scores one key at a time. The specialized
        // paired dots must give bit-identical results at each width.
        const auto simt = f.got_simt, tc = f.got_tc;
        f.compare(n, MaxCap, has_tc, sm, mma, false, true);
        CHECK(std::memcmp(simt.data(), f.got_simt.data(), simt.size() * sizeof(float)) == 0);
        if (has_tc) CHECK(std::memcmp(tc.data(), f.got_tc.data(), tc.size() * sizeof(float)) == 0);
    }
}

// Decode an equivalent flat and compact selection. The first row has
// a partial threshold block before the chunk boundary and the second has
// one after it. Include a masked negative and a future block, remapped
// current rows and an incomplete final block.
void compact_decode_parity(Fixture& f) {
    constexpr int n = 2;
    for (int take : {1, 2, 3, 4}) {
        f.selections({f.pos0 + 3, f.pos0 + 4}, MaxCap, 0, false);
        std::vector<int32_t> runs(n * MaxCap, -1);
        for (int i = 0; i < n; ++i) {
            const int pos = f.steps[i * kStepCount + kStepPos];
            const int last = pos - pos % 4;
            const int partial = 15 + i;
            const int tail = pos - last + 1;
            int width = 0;
            auto* packed = runs.data() + i * MaxCap;
            packed[0] = take == 4 ? 0 : (partial * 4 + take) * 4 + 4 - take;
            for (int j = 0; j <= 512; ++j) {
                const int base = j == 8 ? -4 : j == 31 ? last + 4 : j == 512 ? last :
                                 j == 511 ? last - 4 : j * 4;
                packed[1 + j] = base;
                const int count = j == partial ? take : j == 512 ? tail : 4;
                CHECK(width + count <= MaxCap);
                for (int k = 0; k < count; ++k) f.selected[i * MaxCap + width++] = base + k;
            }
            f.steps[i * kStepCount + kStepWidth] = width;
        }
        f.step.put(f.steps);
        f.src.put(f.binding);
        f.ids.put(f.selected);
        qsa_ext_decode_batch(f.q.ptr, f.src.ptr, f.ids.ptr, MaxCap, f.shapes, f.simt.ptr, f.scratch.ptr,
                             n, nullptr, f.format);
        std::vector<float> flat(n * Q), compact(n * Q);
        f.simt.get(flat.data(), flat.size());
        CHECK(f.status.get().status == 0);
        f.ids.put(runs);
        qsa_ext_decode_batch(f.q.ptr, f.src.ptr, f.ids.ptr, MaxCap, f.shapes, f.simt.ptr, f.scratch.ptr,
                             n, nullptr, f.format, true);
        f.simt.get(compact.data(), compact.size());
        CHECK(f.status.get().status == 0);
        CHECK(std::memcmp(flat.data(), compact.data(), flat.size() * sizeof(float)) == 0);
    }
}

// Exercise a deliberately tiny cache. The same group can supply both
// resident and uncached pages, and the second query crosses a seal.
void streamed_rows(bool has_tc) {
    constexpr int context = 4096, slots = 8, groups = context / 128, cap = 65;
    Fixture f(context, 2);
    Device<int32_t> page(context / 4), block(slots), stamp(slots), ref(slots), ctl(kKvCtlInts),
        misses(slots), victims(slots);
    KvStreamMap map{page.ptr, block.ptr, stamp.ptr, ref.ptr, ctl.ptr, misses.ptr, victims.ptr, context / 4, slots};
    Device<uint8_t> codes(slots * kvarn_page_bytes(kv_ext_kvarn_record_bytes(8)));
    Device<KvarnAffine> affine(8 * groups);
    Device<uint32_t> valid(groups);
    Device<KvarnTraffic> traffic(1);
    KvarnCache cache{page.ptr, codes.ptr, affine.ptr, valid.ptr, traffic.ptr};
    for (unsigned kb = 2; kb <= 8; ++kb) for (unsigned vb = 2; vb <= 8; ++vb) {
        if (!kv_ext_kvarn_pair_compiled(kb, vb)) continue;
        const auto fmt = kv_ext_kvarn_format_for_pair(kb, vb);
        const size_t k_size = 4 * kv_ext_kvarn_record_bytes(kb);
        const size_t v_size = 4 * kv_ext_kvarn_record_bytes(vb);
        f.prepare(fmt, 128, 2047, 2);
        kv_stream_reset(map, nullptr);
        CUDA(cudaMemset(valid.ptr, 0, groups * sizeof(uint32_t)));
        traffic.put(KvarnTraffic{});
        for (int shift : {0, 1, 0}) {
            f.selections({2047, 2048}, cap, cap, false);
            for (int row = 0; row < 2; ++row) {
                for (int i = 0; i < 60; ++i) {
                    // Disjoint four-cell pages, repeated pages and multiple groups.
                    f.selected[row * cap + i] = (i / 8) * 128 + shift * 8 + (i % 8);
                }
                for (int i = 60; i < 64; ++i) f.selected[row * cap + i] = 1792 + i - 60;
            }
            f.ids.put(f.selected);
            qsa_ext_decode_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.simt.ptr,
                                 f.scratch.ptr, 2, nullptr, fmt);
            kvarn_resolve(map, cache, f.desc.ptr, f.ids.ptr, f.step.ptr, 2, cap, nullptr);
            qsa_ext_decode_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.tc.ptr,
                                 f.scratch.ptr, 2, nullptr, fmt, false, &cache);
            std::array<float, 2 * Q> resident{}, streamed{};
            f.simt.get(resident.data(), resident.size());
            f.tc.get(streamed.data(), streamed.size());
            CHECK(f.status.get().status == 0);
            CHECK(std::memcmp(resident.data(), streamed.data(), sizeof(resident)) == 0);
        }
        std::array<int32_t, kKvCtlInts> counters{};
        ctl.get(counters.data(), counters.size());
        CHECK(counters[3] == 0 && counters[10] == 16 && counters[14] == 21);
        const auto measured = traffic.get();
        CHECK(measured.affine > 0 && measured.affine <= 8 * 8 * sizeof(KvarnAffine));
        const uint64_t per_cell = (k_size + v_size) / 128;
        CHECK(measured.provisional == 3 * 4 * per_cell);
        CHECK(measured.direct == measured.provisional + 21 * 2 * 4 * per_cell);
        int32_t pending = 0;
        CUDA(cudaMemcpy(&pending, page.ptr + 1792 / 4, sizeof(pending), cudaMemcpyDeviceToHost));
        CHECK(pending == -1);
        if (has_tc) {
            // Stage only the last group, then poison its canonical record.
            // This also exercises the KVarN8 asynchronous V gather.
            Device<uint8_t> stage(k_size + v_size);
            constexpr int first = 1792 / 128;
            auto* k = static_cast<uint8_t*>(f.desc.get().k_records) + first * k_size;
            auto* v = static_cast<uint8_t*>(f.desc.get().v_records) + first * v_size;
            CUDA(cudaMemcpy(stage.ptr, k, k_size, cudaMemcpyDeviceToDevice));
            CUDA(cudaMemcpy(stage.ptr + k_size, v, v_size, cudaMemcpyDeviceToDevice));
            CHECK(qsa_ext_prompt_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.simt.ptr,
                                      2, nullptr, fmt) == KvExtPromptResult::Launched);
            CUDA(cudaMemset(k, 0xff, k_size));
            CUDA(cudaMemset(v, 0xff, v_size));
            constexpr int temporary = 3;
            Device<uint8_t> tmp(temporary * kvarn_page_bytes(f.desc.get()));
            Device<int32_t> overflow(temporary + 1);
            cache.stage = {stage.ptr, stage.ptr + k_size, first, 1, tmp.ptr, overflow.ptr,
                           overflow.ptr + temporary, temporary};
            kvarn_resolve(map, cache, f.desc.ptr, f.ids.ptr, f.step.ptr, 2, cap, nullptr);
            CHECK(qsa_ext_prompt_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.tc.ptr,
                                      2, nullptr, fmt, &cache) == KvExtPromptResult::Launched);
            std::array<float, 2 * Q> resident{}, streamed{};
            f.simt.get(resident.data(), resident.size());
            f.tc.get(streamed.data(), streamed.size());
            CHECK(f.status.get().status == 0);
            CHECK(std::memcmp(resident.data(), streamed.data(), sizeof(resident)) == 0);
            CHECK(traffic.get().provisional == measured.provisional);
            CHECK(traffic.get().direct - measured.direct == (7 - temporary) * 2 * 4 * per_cell);
            std::array<int32_t, context / 4> pages{};
            page.get(pages.data(), pages.size());
            CHECK(std::count_if(pages.begin(), pages.end(), [](int p) { return p <= -3; }) == temporary);
            kvarn_release_stage(map, cache.stage, nullptr);
            page.get(pages.data(), pages.size());
            CHECK(std::all_of(pages.begin(), pages.end(), [](int p) { return p >= -1; }));
            CHECK(std::count_if(pages.begin(), pages.end(), [](int p) { return p >= 0; }) == slots);

            // Abandon a queued prefetch before attention. Follow the failed
            // join cleanup order on the copy stream, then reuse its scratch.
            if (kb == 4 && vb == 4) {
                cudaStream_t copy{};
                CUDA(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
                kvarn_resolve(map, cache, f.desc.ptr, f.ids.ptr, f.step.ptr, 2, cap, copy);
                kvarn_release_stage(map, cache.stage, copy);
                CUDA(cudaStreamSynchronize(copy));
                int staged = 0;
                CUDA(cudaMemcpy(&staged, cache.stage.count, sizeof(staged), cudaMemcpyDeviceToHost));
                CHECK(staged == temporary);
                page.get(pages.data(), pages.size());
                CHECK(std::all_of(pages.begin(), pages.end(), [](int p) { return p >= -1; }));
                CUDA(cudaStreamDestroy(copy));

                CUDA(cudaMemset(tmp.ptr, 0xff, temporary * kvarn_page_bytes(f.desc.get())));
                kvarn_resolve(map, cache, f.desc.ptr, f.ids.ptr, f.step.ptr, 2, cap, nullptr);
                CHECK(qsa_ext_prompt_batch(f.q.ptr, f.src.ptr, f.ids.ptr, cap, f.shapes, f.tc.ptr,
                                           2, nullptr, fmt, &cache) == KvExtPromptResult::Launched);
                f.tc.get(streamed.data(), streamed.size());
                CHECK(f.status.get().status == 0);
                CHECK(std::memcmp(resident.data(), streamed.data(), sizeof(resident)) == 0);
                kvarn_release_stage(map, cache.stage, nullptr);
                page.get(pages.data(), pages.size());
                CHECK(std::all_of(pages.begin(), pages.end(), [](int p) { return p >= -1; }));
            }
            cache.stage = {};
        }
    }
}

void parity(bool sanitizer, bool has_tc) {
    std::vector<KvExtFormat> formats = {KvExtFormat::Kvarn4, KvExtFormat::Q4_0, KvExtFormat::Int8,
        KvExtFormat::Fp8, KvExtFormat::K8V4, kv_ext_kvarn_format_for_bits(2), kv_ext_kvarn_format_for_bits(3),
        kv_ext_kvarn_format_for_bits(5), kv_ext_kvarn_format_for_bits(6), kv_ext_kvarn_format_for_bits(7),
        kv_ext_kvarn_format_for_bits(8)};
    for (uint32_t k = 2; k <= 8; ++k) {
        for (uint32_t v = 2; v <= 8; ++v) {
            if (k != v && kv_ext_kvarn_pair_compiled(k, v))
                formats.push_back(kv_ext_kvarn_format_for_pair(k, v));
        }
    }
    constexpr int pair_rows = 129, pair_cap = 64, wrap_base = 4096 + 137;
    Fixture f(wrap_base + pair_rows, sanitizer ? pair_rows : 2048);
    Stats all_simt, all_mma;
    kv_ext_attn_counters_reset();
    streamed_rows(has_tc);
    prompt_narrowing(f, has_tc);
    production_writer_parity(has_tc);
    for (const auto fmt : formats) {
        const bool kvarn = kv_ext_is_kvarn(static_cast<uint32_t>(fmt));
        const bool original = fmt == KvExtFormat::Kvarn4;
        const auto name = format_name(fmt);
        Stats sm, mma;
        for (int t : {0, 128, 512, 2048}) {
            if (!kvarn && !t) continue;  // Zero-tail legacy caches use ordinary attention.
            const std::vector<int> boundary = sanitizer ? std::vector<int>{127, 128, 129, 255, 256, 257, 384, 385}
                : std::vector<int>{0, 1, 3, 4, 15, 16, 127, 128, 129, 255, 256, 257, 383, 384, 385};
            for (int p : boundary) {
                f.prepare(fmt, t, p, 1);
                f.selections({p}, p % 2 ? 63 : 65, p % 2 ? 13 : 7, true);
                f.compare(1, p % 2 ? 63 : 65, has_tc, sm, mma);
            }
            const int base = wrap_base;
            f.prepare(fmt, t, base, 5, true);
            if (kvarn && t == 128) {
                selection_boundaries(f, has_tc, sm, mma);
                compact_decode_parity(f);
            }
            for (int cap : {64, 2048, 2051}) {
                if (sanitizer && cap != 64) continue;
                f.selections({base + 2, base, base + 4, base + 1, base + 3}, cap, cap, false);
                const bool check_sources = t == 128 || t == 2048;
                for (int r = 0; r < 5; ++r) {
                    auto* row = f.selected.data() + r * cap;
                    // End the packed body selection at the frontier, with
                    // exact history and current rows in the last three slots.
                    if (check_sources) {
                        // Complete pools reach the last byte of the sealed group.
                        // Leave a partial pool to exercise single-code gathers.
                        const int end = kvarn ? f.seal_at(base) : base - t;
                        std::iota(row, row + cap - 4, std::max(0, end - (cap - 4)));
                        std::fill(row + std::min(end, cap - 4), row + cap - 4, -1);
                        row[cap - 4] = end - 1;
                    }
                    row[cap - 2] = base - 1;
                    row[cap - 3] = (t == 2048 ? 4095 : base - 17);
                }
                if (check_sources) {
                    int body_cells = 0, ring_cells = 0, current_cells = 0;
                    for (int r = 0; r < 5; ++r) {
                        const int q_pos = f.steps[r * kStepCount + kStepPos];
                        const int width = f.steps[r * kStepCount + kStepWidth];
                        for (int c = 0; c < width; ++c) {
                            const int p = f.selected[r * cap + c];
                            if (p < 0 || p > q_pos) continue;
                            if (p < (kvarn ? f.seal_at(q_pos) : q_pos + 1 - t)) ++body_cells;
                            else if (p < base) ++ring_cells;
                            else ++current_cells;
                        }
                    }
                    std::printf("%s T=%d cap=%d selected cells %s=%d Ring=%d Current=%d\n",
                                name.c_str(), t, cap, kvarn ? "Sealed" : "LegacyBody", body_cells, ring_cells, current_cells);
                    std::fflush(stdout);
                    CHECK(body_cells > 0 && ring_cells > 0 && current_cells > 0);
                }
                f.ids.put(f.selected);
                if (sanitizer && check_sources) {
                    Stats mix_sm, mix_mma;
                    f.compare(5, cap, has_tc, mix_sm, mix_mma);
                    std::printf("%s sanitizer mixed SIMT max abs %.12g rel %.12g | TC max abs %.12g rel %.12g\n",
                                name.c_str(), mix_sm.abs, mix_sm.rel, mix_mma.abs, mix_mma.rel);
                    sm.abs = std::max(sm.abs, mix_sm.abs);
                    sm.rel = std::max(sm.rel, mix_sm.rel);
                    mma.abs = std::max(mma.abs, mix_mma.abs);
                    mma.rel = std::max(mma.rel, mix_mma.rel);
                } else {
                    f.compare(5, cap, has_tc, sm, mma);
                }
            }
            f.selections({base, base + 1}, 65, 0, false);
            f.steps[7] = 65;
            std::fill(f.selected.begin() + 65, f.selected.end(), -1);
            f.step.put(f.steps); f.ids.put(f.selected);
            f.compare(2, 65, has_tc, sm, mma);
        }
        if (fmt == KvExtFormat::Kvarn4 || fmt == KvExtFormat::Kvarn8 || fmt == KvExtFormat::Int8) {
            // Single-query prompt dispatch gets repeated and distinct selections,
            // an empty selection, and a final query after the full groups.
            constexpr int base = 4096 + 137;
            std::vector<int> positions(pair_rows);
            std::iota(positions.begin(), positions.end(), base);
            f.prepare(fmt, 2048, base, pair_rows);
            f.selections(positions, pair_cap, pair_cap, false);
            for (int r = 0; r < pair_rows; ++r) {
                auto* row = f.selected.data() + r * pair_cap;
                std::iota(row + 8, row + 32, f.seal_at(base) - 24);
                if (r % 4 >= 2) row[12] += r & 1;
                row[pair_cap - 3] = 4095;
                row[pair_cap - 2] = base - 1;
            }
            f.steps[3] = 0;
            f.step.put(f.steps);
            f.ids.put(f.selected);
            f.compare(pair_rows, pair_cap, has_tc, sm, mma);
        }
        if (original) visibility_and_replay(f, has_tc, sm, mma);
        if (!sanitizer && original) {
            for (int n : {128, 512, 2048}) {
                std::vector<int> pos(n);
                std::iota(pos.begin(), pos.end(), 256);
                f.prepare(fmt, 128, 256, n);
                f.selections(pos, 65, 13, true);
                for (int r = 0; r < n; ++r) {
                    auto* row = f.selected.data() + r * 65;
                    std::replace(row, row + 13, pos[r] - 1, -1);
                    std::replace(row, row + 13, pos[r] - 17, -1);
                    row[7] = pos[r] - 1;
                    row[8] = pos[r] - 17;
                }
                f.ids.put(f.selected);
                f.compare(n, 65, has_tc, sm, mma, true);
            }
        }
        std::printf("%s SIMT max abs %.12g rel %.12g | TC max abs %.12g rel %.12g\n",
                    name.c_str(), sm.abs, sm.rel, mma.abs, mma.rel);
        std::fflush(stdout);
        all_simt.abs = std::max(all_simt.abs, sm.abs);
        all_simt.rel = std::max(all_simt.rel, sm.rel);
        all_mma.abs = std::max(all_mma.abs, mma.abs);
        all_mma.rel = std::max(all_mma.rel, mma.rel);
    }
    const auto routes = kv_ext_attn_counters_read();
    CHECK(routes.simt > 0 && (routes.tensor_core > 0) == has_tc);
    std::printf("All SIMT max abs %.12g rel %.12g | TC max abs %.12g rel %.12g | launches SIMT %llu TC %llu\n",
                all_simt.abs, all_simt.rel, all_mma.abs, all_mma.rel,
                static_cast<unsigned long long>(routes.simt), static_cast<unsigned long long>(routes.tensor_core));
    std::fflush(stdout);
}

template<class Launch>
float time_ms(int repeats, Launch launch, bool graph = false) {
    cudaEvent_t start{}, stop{};
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    CUDA(cudaStreamSynchronize(nullptr));
    launch();
    cudaGraph_t captured{};
    cudaGraphExec_t executable{};
    if (graph) {
        CUDA(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < repeats; ++i) launch();
        CUDA(cudaStreamEndCapture(cudaStreamPerThread, &captured));
        CUDA(cudaGraphInstantiate(&executable, captured, 0));
    }
    CUDA(cudaEventRecord(start, cudaStreamPerThread));
    if (graph) CUDA(cudaGraphLaunch(executable, cudaStreamPerThread));
    else for (int i = 0; i < repeats; ++i) launch();
    CUDA(cudaEventRecord(stop, cudaStreamPerThread));
    CUDA(cudaEventSynchronize(stop));
    float elapsed = 0;
    CUDA(cudaEventElapsedTime(&elapsed, start, stop));
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    if (graph) {
        CUDA(cudaGraphExecDestroy(executable));
        CUDA(cudaGraphDestroy(captured));
    }
    return elapsed / repeats;
}

void benchmark(const cudaDeviceProp& prop, bool graph) {
    constexpr int N = 2048, Cap = 2051, Pools = Cap / 4;
    CHECK(prop.major >= 8 && qsa_real_shapes().n_head == 16);
    std::printf("%s sm_%d%d, CUDA event means (ms)\n", prop.name, prop.major, prop.minor);
    std::puts("context,format,tail,phase,n_q,width,eager_ms,graph_ms");
    std::fflush(stdout);
    for (int depth : {65536, 131072}) {
        // The benchmark only needs device caches. Upload one plane at a time
        // and release its host image before creating the next one.
        Fixture f(depth, N, false);
        const int base = depth - N;
        std::vector<int> positions(N);
        std::iota(positions.begin(), positions.end(), base);
        f.selections(positions, Cap, Cap, false);
        // Complete selected pools span the logical context. Preserve ascending
        // logical order and include the exact frontier and current pool.
        for (int i = 0; i < N; ++i) {
            const int pos = positions[i];
            const int history = (pos - 2) / 4 - 1;
            for (int j = 0; j < Pools - 1; ++j) {
                const int lower = j * history / (Pools - 1);
                const int upper = (j + 1) * history / (Pools - 1);
                const int pool = j ? lower + hash(i / 4 + j * 3253) % (upper - lower) : 0;
                for (int g = 0; g < 4; ++g) f.selected[i * Cap + j * 4 + g] = pool * 4 + g;
            }
            int* begin = f.selected.data() + i * Cap;
            for (int g = 0; g < 4; ++g) begin[(Pools - 1) * 4 + g] = history * 4 + g;
            for (int g = 0; g < 3; ++g) begin[Pools * 4 + g] = pos - 2 + g;
        }
        f.ids.put(f.selected);
        const auto measure = [&](KvExtFormat format, int tail, bool extended) {
            f.prepare(format, tail, base, N);
            auto pools = f.legacy;
            if (format == KvExtFormat::Q4_0) {
                pools.k_q = pools.v_q = nullptr;
                pools.k_scale = pools.v_scale = nullptr;
            } else {
                pools.k_q4 = pools.v_q4 = nullptr;
            }
            const float prefill = time_ms(8, [&] {
                if (extended)
                    CHECK(qsa_ext_prompt_batch(f.q.ptr, f.src.ptr, f.ids.ptr, Cap, f.shapes,
                                               f.tc.ptr, N, cudaStreamPerThread, format) == KvExtPromptResult::Launched);
                else
                    CHECK(qsa_prompt_attn_batch(f.q.ptr, pools, f.ids.ptr, f.step.ptr, Cap, f.shapes,
                                               f.tc.ptr, N, cudaStreamPerThread));
            });
            CHECK(f.status.get().status == 0);
            std::printf("%d,%s,%d,prefill,%d,%d,%.9f,\n", depth, format_name(format).c_str(), tail, N, Cap, prefill);

            if (extended) f.prepare(format, tail, depth - 12, 12);
            for (int rows : {1, 2, 6, 12}) {
                const int first = N - rows;
                const auto* step = f.step.ptr + first * 4;
                const auto* ids = f.ids.ptr + first * Cap;
                const auto* q = f.q.ptr + first * Q;
                if (extended) {
                    auto binding = f.binding;
                    binding.step = step;
                    f.src.put(binding);
                }
                const auto launch = [&] {
                    if (extended)
                        qsa_ext_decode_batch(q, f.src.ptr, ids, Cap, f.shapes, f.simt.ptr, f.scratch.ptr,
                                             rows, cudaStreamPerThread, format);
                    else
                        qsa_decode_attn_batch(q, pools, ids, step, Cap, f.shapes, f.scratch.ptr, f.simt.ptr,
                                              rows, cudaStreamPerThread);
                };
                const float eager = graph ? 0.f : time_ms(200, launch);
                const float captured = time_ms(200, launch, true);
                CHECK(f.status.get().status == 0);
                std::printf("%d,%s,%d,decode,%d,%d,%.9f,%.9f\n",
                            depth, format_name(format).c_str(), tail, rows, Cap, eager, captured);
            }
        };
        for (const auto baseline : {KvExtFormat::Q4_0, KvExtFormat::Int8}) {
            measure(baseline, 0, false);
            measure(baseline, 2048, true);
            const int first = baseline == KvExtFormat::Q4_0 ? 2 : 5;
            const int last = baseline == KvExtFormat::Q4_0 ? 4 : 8;
            for (int bits = first; bits <= last; ++bits)
                for (int tail : {128, 2048}) measure(kv_ext_kvarn_format_for_bits(bits), tail, true);
        }
        measure(kv_ext_kvarn_format_for_pair(6, 4), 128, true);
        measure(kv_ext_kvarn_format_for_pair(8, 6), 128, true);
        std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool sanitizer = argc == 2 && std::strcmp(argv[1], "--sanitizer") == 0;
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    const bool graph_bench = argc == 2 && std::strcmp(argv[1], "--bench-graph") == 0;
    CHECK(argc == 1 || sanitizer || bench || graph_bench);
    const auto shapes = qsa_real_shapes();
    if (shapes.n_head != 16 || shapes.n_head_kv != kKvExtKvHeads ||
        shapes.head_dim != kKvExtHeadDim || shapes.page_size != kKvExtPageCells) {
        std::puts("Extended attention parity requires the q4_lite geometry");
        return 77;
    }
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    const char* env = std::getenv("STRATA_PROMPT_ATTN_Q4");
    if (bench || graph_bench) benchmark(prop, graph_bench);
    else parity(sanitizer, prop.major >= 8 && !(env && std::strcmp(env, "0") == 0));
}
