#include "strata/kernels/kv_kvarn.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/qsa.hpp"
#if defined(STRATA_HAS_KV_EXT) && !defined(STRATA_KV_EXT_STANDALONE_TEST)
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_kvarn_stream.hpp"
#include "strata/kernels/qsa_ext_attn.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

using namespace strata::kernels;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::exit(1); \
} } while (false)
#define CUDA(call) do { const auto error = (call); if (error != cudaSuccess) { \
    std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #call, cudaGetErrorString(error)); std::exit(1); \
} } while (false)

constexpr uint32_t heads = 2, dim = 256, stride = heads * dim;
constexpr uint32_t records_per_group = heads * (dim / 128);
constexpr uint32_t tile_elements = 128 * 128;

template<class T>
class Buffer {
public:
    explicit Buffer(size_t size) : size_(size) {
        if (size_) CUDA(cudaMalloc(&ptr, size_ * sizeof(T)));
    }
    ~Buffer() { if (ptr) CUDA(cudaFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void put(const T* source, size_t count) {
        CHECK(count <= size_);
        if (count) {
            CUDA(cudaMemcpy(ptr, source, count * sizeof(T), cudaMemcpyHostToDevice));
            // The fixtures launch into a nonblocking stream. Complete the
            // default-stream upload before any of those consumers are submitted.
            CUDA(cudaStreamSynchronize(nullptr));
        }
    }

    std::vector<T> get() const {
        std::vector<T> result(size_);
        if (size_) CUDA(cudaMemcpy(result.data(), ptr, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }

    T get_one() const {
        T result{};
        CHECK(size_);
        CUDA(cudaMemcpy(&result, ptr, sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }

    T* ptr = nullptr;

private:
    size_t size_;
};

struct Stream {
    cudaStream_t handle{};
    Stream() { CUDA(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { CUDA(cudaStreamDestroy(handle)); }
    void sync() const { CUDA(cudaStreamSynchronize(handle)); }
    operator cudaStream_t() const { return handle; }
};

struct Cache {
    Buffer<KvExtState> state{1};
    Buffer<KvExtDesc> desc{1};
    Buffer<uint8_t> kr, vr;
    Buffer<uint16_t> kt, vt;
    KvExtDesc host{};
    uint32_t ring_rows;

    Cache(uint32_t context, uint32_t tail, uint32_t rewind,
          uint32_t iterations, const Stream& stream, KvExtFormat format = KvExtFormat::Kvarn4)
        : Cache(sizing(context, tail, rewind, format), context, tail, rewind, iterations, stream, format) {}

private:
    static KvExtLayout sizing(uint32_t context, uint32_t tail, uint32_t rewind, KvExtFormat format) {
        KvExtLayout layout{};
        const auto id = static_cast<uint32_t>(format);
        CHECK(kv_ext_layout(context, tail, rewind, kv_ext_is_kvarn(id) ? 128 : 0,
                            heads, dim, layout, kv_ext_kvarn_k_bits(id), kv_ext_kvarn_v_bits(id)));
        return layout;
    }

    Cache(KvExtLayout layout, uint32_t context, uint32_t tail, uint32_t rewind,
          uint32_t iterations, const Stream& stream, KvExtFormat format)
        : kr(layout.k_plane_bytes), vr(layout.v_plane_bytes),
          kt(layout.ring_capacity * stride), vt(layout.ring_capacity * stride),
          ring_rows(static_cast<uint32_t>(layout.ring_capacity)) {
        host.k_records = kr.ptr;
        host.v_records = vr.ptr;
        host.k_ring = kt.ptr;
        host.v_ring = vt.ptr;
        host.state = state.ptr;
        host.max_context = context;
        host.ring_mask = ring_rows ? ring_rows - 1 : 0;
        host.tail_tokens = tail;
        host.format = static_cast<uint32_t>(format);
        host.basis_flags = KvExtRotateK | KvExtRotateV;
        host.iterations = iterations;
        host.rewind_horizon = rewind;
        host.abi_version = kv_ext_abi_version;
        host.record_bytes = kv_ext_kvarn_record_bytes(kv_ext_kvarn_k_bits(host.format));
        desc.put(&host, 1);
        CUDA(kv_ext_state_init(state.ptr, stream));
    }
};

static uint16_t fixture(uint32_t p, uint32_t channel, bool key) {
    const auto slice = channel / 128;
    const int c = channel % 128;
    // Distinct planes, heads and slices, with groupwise constant/impulse and
    // bounded dyadic input that also exercises both half2 components.
    const uint32_t g = p / 128, token = p % 128;
    if (g % 4 == 0) return f16_from_f32(float(int(slice) + (key ? 1 : -3)));
    if (g % 4 == 1) return f16_from_f32(token == (channel % 128) ? (key ? 1.0f : -0.5f) : 0.0f);
    uint32_t rng = (p * stride + channel + (key ? 1291u : 8543u)) * 747796405u + 2891336453u;
    rng = ((rng >> ((rng >> 28) + 4)) ^ rng) * 277803737u;
    if (g % 4 == 2) return f16_from_f32(float(int((rng >> 24) & 63) - 32) / 32);
    return f16_from_f32(float(int(token) + c - 128) / 64.0f);
}

static std::vector<uint16_t> input(uint32_t rows, bool key) {
    std::vector<uint16_t> data(size_t{rows} * stride);
    for (uint32_t p = 0; p < rows; ++p) {
        for (uint32_t c = 0; c < stride; ++c) data[p * stride + c] = fixture(p, c, key);
    }
    return data;
}

static void assert_records_equal(const uint8_t* a, const uint8_t* b, uint32_t bytes,
                                 bool key, uint32_t record, uint32_t bits) {
    for (uint32_t i = 0; i < bytes; ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "kvarn%u %s record %u byte %u: CPU %02x, CUDA %02x\n",
                         bits, key ? "K" : "V", record, i, unsigned(a[i]), unsigned(b[i]));
            std::exit(1);
        }
    }
}

static std::vector<uint8_t> verify_plane(const Buffer<uint8_t>& buffer,
                                         uint32_t first, uint32_t end,
                                         uint32_t iterations, bool key, const Stream& stream,
                                         KvExtFormat format = KvExtFormat::Kvarn4) {
    const auto id = static_cast<uint32_t>(format);
    const auto bits = key ? kv_ext_kvarn_k_bits(id) : kv_ext_kvarn_v_bits(id);
    const auto actual = buffer.get();
    const uint32_t count = (end / 128) * records_per_group;
    const uint32_t bytes = kv_ext_kvarn_record_bytes(bits);
    CHECK(actual.size() == size_t{count} * bytes);
    Buffer<float> unpacked(size_t{count} * tile_elements);
    CUDA(kvarn_unpack_records_cuda(buffer.ptr, count, unpacked.ptr, stream, format, key));
    stream.sync();
    const auto reconstructed = unpacked.get();
    std::array<uint16_t, tile_elements> tile;
    std::array<float, tile_elements> decoded;
    std::vector<uint8_t> expected(bytes);
    for (uint32_t group = first; group < end; group += 128) {
        for (uint32_t slice = 0; slice < records_per_group; ++slice) {
            for (uint32_t r = 0; r < 128; ++r) {
                for (uint32_t c = 0; c < 128; ++c) {
                    tile[r * 128 + c] = fixture(group + (key ? c : r), slice * 128 + (key ? r : c), key);
                }
            }
            const uint32_t index = (group / 128) * records_per_group + slice;
            const auto* gpu = actual.data() + size_t{index} * bytes;
            CHECK(kvarn_encode_tile_cpu_fp32(tile.data(), iterations, bits, expected.data()));
            if (key) {
                // Independently transpose the old feature-major code stream.
                const auto legacy = expected;
                const uint32_t payload = 2048 * bits;
                std::fill_n(expected.begin(), payload, uint8_t{0});
                for (uint32_t f = 0; f < 128; ++f) for (uint32_t g = 0; g < 128; ++g) {
                    for (uint32_t b = 0; b < bits; ++b) {
                        const uint32_t src = (f * 128 + g) * bits + b, dst = (g * 128 + f) * bits + b;
                        expected[dst / 8] |= ((legacy[src / 8] >> (src % 8)) & 1u) << (dst % 8);
                    }
                }
            }
            assert_records_equal(expected.data(), gpu, bytes, key, index, bits);
            std::vector<uint8_t> cpu(bytes);
            CHECK(kvarn_encode_tile_cpu_fp32(tile.data(), iterations, bits, cpu.data(), key));
            assert_records_equal(expected.data(), cpu.data(), bytes, key, index, bits);
            CHECK(kvarn_decode_tile_cpu(gpu, bits, decoded.data(), key));
            CHECK(std::memcmp(decoded.data(), reconstructed.data() + size_t{index} * tile_elements,
                              sizeof(decoded)) == 0);
        }
    }
    return actual;
}

#if defined(STRATA_HAS_KV_EXT) && !defined(STRATA_KV_EXT_STANDALONE_TEST)
static void fused_query_parity(const Stream& stream) {
    constexpr int rows = 17, n = rows * 256;
    std::vector<float> q(2 * n), gamma(256);
    int pos[rows];
    for (int i = 0; i < 2 * n; ++i) q[i] = float((i * 37 % 251) - 125) / 31;
    for (int i = 0; i < 256; ++i) gamma[i] = (i % 13 + 1) * 0.125f;
    for (int i = 0; i < rows; ++i) pos[i] = i * 16375;
    Buffer<float> src(q.size()), w(256), reference(n), fused(n), raw(n);
    Buffer<int> positions(rows);
    src.put(q.data(), q.size());
    w.put(gamma.data(), gamma.size());
    positions.put(pos, rows);
    native_qsa_rms_norm_rope(src.ptr, 512, w.ptr, raw.ptr, rows, 256, 64, 1e-6f, {}, positions.ptr, stream.handle);
    fwht256_cuda(raw.ptr, reference.ptr, rows, stream.handle);
    native_qsa_rms_norm_rope_rotated(src.ptr, 512, w.ptr, fused.ptr, rows, 256, 64, 1e-6f, {}, positions.ptr, stream.handle);
    stream.sync();
    CHECK(std::memcmp(reference.get().data(), fused.get().data(), n * sizeof(float)) == 0);
    native_qsa_gate_apply(reference.ptr, src.ptr, reference.ptr, rows, 256, stream.handle);
    native_qsa_rotated_gate(raw.ptr, src.ptr, fused.ptr, rows, stream.handle);
    stream.sync();
    CHECK(std::memcmp(reference.get().data(), fused.get().data(), n * sizeof(float)) == 0);
}

static void staged_gdn_parity(const Stream& stream) {
    constexpr int S = 128, hk = 2, hv = 4, C = S * (2 * hk + hv), V = S * hv;
    constexpr int matrix = S * V, count = matrix + 3 * C;
    auto fill = [](Buffer<float>& b, int size, int seed) {
        std::vector<float> v(size);
        for (int i = 0; i < size; ++i) v[i] = float(((i + seed) * 37 % 251) - 125) / 513;
        b.put(v.data(), size);
        return v;
    };
    Buffer<float> baseline(count), staged(count), h(2 * C), qkv(2 * C), gate(hv), beta(hv);
    Buffer<float> z(V), gamma(S), ref(V), y(V);
    Buffer<int32_t> keep(1);
    const auto initial = fill(baseline, count, 3);
    staged.put(initial.data(), count);
    fill(h, 2 * C, 2);
    fill(qkv, 2 * C, 8);
    fill(gate, hv, 7);
    fill(beta, hv, 6);
    fill(z, V, 1);
    fill(gamma, S, 9);
    gdn_step_norm_multi(baseline.ptr, h.ptr, C, gate.ptr, beta.ptr, z.ptr, gamma.ptr, 1e-6f, ref.ptr,
                        hk, hv, 1, nullptr, stream.handle);
    gdn_stage_one(staged.ptr, h.ptr, C, gate.ptr, beta.ptr, z.ptr, gamma.ptr, 1e-6f, y.ptr,
                  hk, hv, stream.handle, nullptr);
    stream.sync();
    CHECK(std::memcmp(ref.get().data(), y.get().data(), V * sizeof(float)) == 0);
    CHECK(std::memcmp(staged.get().data(), initial.data(), count * sizeof(float)) == 0);
    for (int32_t accepted : {0, 1}) {
        keep.put(&accepted, 1);
        const bool ordinary = gdn_commit_layers(baseline.ptr, count, matrix, qkv.ptr, 2 * C, h.ptr, 2 * C,
                                               gate.ptr, beta.ptr, hv, C, hk, hv, 2, 1, keep.ptr, stream.handle);
        const bool used = gdn_commit_staged_layers(staged.ptr, count, matrix, qkv.ptr, 2 * C, h.ptr, 2 * C,
                                                  gate.ptr, beta.ptr, hv, C, hk, hv, 2, 1, keep.ptr, stream.handle);
        stream.sync();
        CHECK(ordinary == used);
        CHECK(std::memcmp(baseline.get().data(), staged.get().data(), count * sizeof(float)) == 0);
        if (ordinary) CHECK((staged.get() != initial) == (accepted == 1));
    }
}
#endif

static void stage_and_fwht(const Stream& stream) {
    constexpr uint32_t rows = 259;
    std::vector<float> values(rows * 256);
    for (uint32_t i = 0; i < 256; ++i) values[i * 256 + i] = 16;
    for (int i = 0; i < 256; ++i) {
        values[256 * 256 + i] = (i % 3 == 0 ? -1 : 1) * (i % 31) / 16.0f;
        values[257 * 256 + i] = i % 2 ? -0.0f : 0.0f;
        values[258 * 256 + i] = (i % 2 ? -1 : 1) * (i + 1) * 0x1p-140f;
    }
    Buffer<float> src(values.size()), dst(values.size());
    Buffer<uint16_t> k(values.size()), v(values.size());
    Buffer<KvExtState> state(1);
    src.put(values.data(), values.size());
    CUDA(kv_ext_state_init(state.ptr, stream));
    fwht256_cuda(src.ptr, dst.ptr, rows, stream.handle);
    CUDA(kv_ext_stage_fp16_from_fp32(state.ptr, dst.ptr, dst.ptr, k.ptr, v.ptr, values.size(), stream));
    stream.sync();
    const auto actual = dst.get();
    const auto staged = k.get();
    CHECK(staged == v.get());
    CHECK(state.get_one().status == 0);
    for (uint32_t i = 0; i < rows; ++i) {
        float expected[256];
        fwht256_cpu_ref(values.data() + i * 256, expected);
        CHECK(std::memcmp(expected, actual.data() + i * 256, sizeof(expected)) == 0);
        for (uint32_t c = 0; c < 256; ++c) CHECK(staged[i * 256 + c] == f16_from_f32(expected[c]));
    }

    using limits = std::numeric_limits<float>;
    const float edge[] = {0.0f, -0.0f, 0x1p-25f, 0x1.8p-24f, 1.00048828125f, 1.00146484375f, 65504.0f};
    constexpr uint16_t bits[] = {0x0000, 0x8000, 0x0000, 0x0002, 0x3c00, 0x3c02, 0x7bff};
    src.put(edge, std::size(edge));
    CUDA(kv_ext_stage_fp16_from_fp32(state.ptr, src.ptr, src.ptr, k.ptr, v.ptr, std::size(edge), stream));
    stream.sync();
    CHECK(std::memcmp(k.get().data(), bits, sizeof(bits)) == 0);
    for (const float bad : {limits::quiet_NaN(), limits::infinity(), -limits::infinity(), 65536.0f}) {
        src.put(&bad, 1);
        CUDA(kv_ext_state_reset(state.ptr, stream));
        CUDA(kv_ext_stage_fp16_from_fp32(state.ptr, src.ptr, src.ptr, k.ptr, v.ptr, 1, stream));
        stream.sync();
        const auto error = state.get_one();
        CHECK(error.status == static_cast<uint32_t>(KvExtStatus::NonFinite));
        CHECK(!error.committed_end && error.sealed_until == 0 && !error.reserved_zero);
    }
}

static void verify_exact(const Cache& cache, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v,
                         uint32_t end, uint32_t epoch) {
    const auto state = cache.state.get_one();
    const auto& desc = cache.host;
    const auto group = kv_ext_group_size(desc);
    const auto retained = kv_ext_retained_lower_bound(end, desc.tail_tokens, desc.rewind_horizon, group);
    const auto boundary = kv_ext_sealed_until(end, desc.tail_tokens, group);
    CHECK(state.status == 0 && state.epoch == epoch && state.committed_end == end && state.pending_end == end);
    CHECK(state.sealed_until == boundary && state.pending_sealed_until == boundary);
    CHECK(state.tail_valid_from == retained && state.reserved_zero == 0);
    // Untouched ring slots are intentionally uninitialized.
    for (uint32_t p = retained; p < end; ++p) {
        const uint32_t slot = p & desc.ring_mask;
        uint16_t kr[stride], vr[stride];
        CUDA(cudaMemcpy(kr, cache.kt.ptr + slot * stride, sizeof(kr), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(vr, cache.vt.ptr + slot * stride, sizeof(vr), cudaMemcpyDeviceToHost));
        if (std::memcmp(kr, k.data() + p * stride, sizeof(kr)) != 0 ||
            std::memcmp(vr, v.data() + p * stride, sizeof(vr)) != 0) {
            std::fprintf(stderr, "ring mismatch at position %u (slot %u), end %u, epoch %u\n", p, slot, end, epoch);
            std::exit(1);
        }
    }
}

static void eager_append(Cache& cache, KvExtAppend append, KvExtCurrent current, const Stream& stream) {
    CUDA(kv_ext_prepare_host(cache.desc.ptr, append, stream));
    if (kv_ext_group_size(cache.host)) {
        CUDA(kvarn_seal_eligible_host(cache.desc.ptr, append, current, heads, dim,
                                     cache.host.tail_tokens, stream,
                                     static_cast<KvExtFormat>(cache.host.format)));
    }
    CUDA(kv_ext_commit_exact_host(cache.desc.ptr, append, current, stride, stream, cache.ring_rows));
    CUDA(kv_ext_publish_host(cache.desc.ptr, append, stream));
}

#if defined(STRATA_HAS_KV_EXT) && !defined(STRATA_KV_EXT_STANDALONE_TEST)
static void tree_window_parity(const Stream& stream, uint32_t tail, uint32_t end,
                               KvExtFormat format = KvExtFormat::Kvarn4) {
    constexpr int T = 8, Q = 16 * 256;
    constexpr int32_t parent[T]{-1, 0, 0, 1, 2, 1, 4, 6};
    constexpr int32_t path[]{0, 2, 4, 6, 7}; // reject siblings 1, 3, 5
    constexpr int32_t keep = 5;
    const uint32_t base = end - T;
    CHECK(kv_ext_tree_cap(base, T, tail) == T);
    Cache cache(end, tail, 128, 16, stream, format);
    auto k = input(end, true), v = input(end, false);
    for (int i = 0; i < T; ++i) {
        for (unsigned j = 0; j < stride; ++j) {
            k[(base + i) * stride + j] = f16_from_f32(float(i + 1) / 32);
            v[(base + i) * stride + j] = f16_from_f32(float(i + 1));
        }
    }
    Buffer<uint16_t> kc(k.size()), vc(v.size());
    kc.put(k.data(), k.size());
    vc.put(v.data(), v.size());
    eager_append(cache, {0, base, 1}, {kc.ptr, vc.ptr}, stream);
    const KvExtCurrent current{kc.ptr + base * stride, vc.ptr + base * stride};
    const KvExtAppend append{base, end, 2};
    auto prepare = [&] {
        CUDA(kv_ext_prepare_host(cache.desc.ptr, append, stream));
        CUDA(kvarn_seal_eligible_host(cache.desc.ptr, append, current, heads, dim, tail, stream, format));
    };
    prepare();
    stream.sync();

    // Compare every node's result with an independent linear decode of
    // its ancestry. Give each sibling distinct K and V so leakage is visible.
    std::vector<int32_t> ids(T * end, -1), steps(T * kStepCount);
    uint32_t ancestors[T]{};
    for (int u = 0; u < T; ++u) {
        if (u) ancestors[u] = ancestors[parent[u]] | (1u << parent[u]);
        for (uint32_t p = 0; p < base; ++p) ids[u * end + p] = p;
        steps[u * kStepCount + kStepPos] = base + u;
        steps[u * kStepCount + kStepWidth] = base;
        steps[u * kStepCount + kStepNKv] = base;
        steps[u * kStepCount + kStepNBid] = base / 4;
    }
    Buffer<int32_t> d_ids(ids.size()), d_steps(steps.size()), attn(steps.size());
    Buffer<uint32_t> masks(T);
    Buffer<KvExtQuerySrc> src(1);
    Buffer<float> q(T * Q), out(T * Q), linear(Q);
    Buffer<float> scratch(T * qsa_ext_decode_attn_scratch_floats(end, 16));
    const std::vector<float> query(T * Q, 0.03125f);
    q.put(query.data(), query.size());
    d_ids.put(ids.data(), ids.size());
    d_steps.put(steps.data(), steps.size());
    masks.put(ancestors, T);
    const KvExtQuerySrc bound{cache.desc.ptr, current.k, current.v, d_steps.ptr, nullptr, base, T, nullptr, 2, 0};
    src.put(&bound, 1);
    qsa_tree_append_ancestors(d_ids.ptr, d_steps.ptr, attn.ptr, masks.ptr, T, end, stream);
    CUDA(kv_ext_set_query_steps(src.ptr, attn.ptr, stream));
    const auto shapes = qsa_real_shapes();
    qsa_ext_decode_batch(q.ptr, src.ptr, d_ids.ptr, end, shapes, out.ptr, scratch.ptr, T, stream, format);
    stream.sync();
    const auto got = out.get();
    if (tail == 0) {
        // The exact QSA window refers to every historical page, so its
        // repeated visits alone can only overflow. Prime two disjoint hot
        // sets to exercise a tree after eviction as well as direct reads.
        constexpr int slots = 8, groups = 16;
        Buffer<int32_t> pages(end / 4), blocks(slots), stamps(slots), refs(slots), ctl(kKvCtlInts),
            misses(slots), victims(slots), hot_ids(slots * 4), hot_step(kStepCount);
        KvStreamMap stream_map{pages.ptr, blocks.ptr, stamps.ptr, refs.ptr, ctl.ptr, misses.ptr, victims.ptr,
                               int(end / 4), slots};
        Buffer<uint8_t> codes(slots * kvarn_page_bytes(cache.host));
        Buffer<KvarnAffine> affine(8 * groups);
        Buffer<uint32_t> valid(groups);
        Buffer<KvarnTraffic> traffic(1);
        KvarnCache hot{pages.ptr, codes.ptr, affine.ptr, valid.ptr, traffic.ptr};
        kv_stream_reset(stream_map, stream);
        CUDA(cudaMemsetAsync(valid.ptr, 0, groups * sizeof(uint32_t), stream));
        CUDA(cudaMemsetAsync(traffic.ptr, 0, sizeof(KvarnTraffic), stream));
        int32_t step[kStepCount]{};
        step[kStepPos] = base;
        step[kStepWidth] = slots * 4;
        hot_step.put(step, kStepCount);
        for (int start : {0, 128}) {
            int32_t hot_set[slots * 4]{};
            for (int j = 0; j < slots * 4; ++j) hot_set[j] = start + j;
            hot_ids.put(hot_set, slots * 4);
            kvarn_resolve(stream_map, hot, cache.desc.ptr, hot_ids.ptr, hot_step.ptr, 1, slots * 4, stream);
            stream.sync();
        }
        CHECK(ctl.get()[10] == slots);
        kvarn_resolve(stream_map, hot, cache.desc.ptr, d_ids.ptr, attn.ptr, T, end, stream);
        qsa_ext_decode_batch(q.ptr, src.ptr, d_ids.ptr, end, shapes, out.ptr, scratch.ptr, T, stream,
                             format, false, &hot);
        stream.sync();
        CHECK(cache.state.get_one().status == 0 && got == out.get() && traffic.get_one().direct > 0);
        std::printf("tree: tail=0 evictions=%d direct_bytes=%llu streamed=resident\n",
                    ctl.get()[10], (unsigned long long) traffic.get_one().direct);
    }
    Buffer<int32_t> map(T);
    for (int u = 0; u < T; ++u) {
        int32_t chain[T]{};
        int count = 0;
        for (int j = 0; j <= u; ++j)
            if (j == u || (ancestors[u] & (1u << j))) chain[count++] = j;
        for (uint32_t j = 0; j < base + count; ++j) ids[j] = j;
        d_ids.put(ids.data(), end);
        map.put(chain, T);
        int32_t step[kStepCount]{};
        qsa_step_fill(step, base + count - 1, shapes);
        attn.put(step, kStepCount);
        auto ref = bound;
        ref.step = attn.ptr;
        ref.pos_to_cur_row = map.ptr;
        src.put(&ref, 1);
        qsa_ext_decode_step(q.ptr, src.ptr, d_ids.ptr, end, shapes, linear.ptr, scratch.ptr, stream, format);
        stream.sync();
        const auto expected = linear.get();
        CHECK(std::equal(expected.begin(), expected.end(), got.begin() + u * Q));
    }

    KvExtCommitLayers layers{};
    layers.count = 1;
    layers.desc[0] = cache.desc.ptr;
    layers.current[0] = current;
    Buffer<int32_t> accepted(1), selected(T);
    selected.put(path, keep);
    const int32_t cancel = 0;
    accepted.put(&cancel, 1);
    CUDA(kv_ext_commit_layers(layers, d_steps.ptr, T, accepted.ptr, stream));
    stream.sync();
    verify_exact(cache, k, v, base, 2);
    accepted.put(&keep, 1);
    prepare();
    stream.sync();
    // An out-of-bounds path must leave the committed frontier intact.
    const auto staged = cache.state.get_one();
    const int32_t bad[]{0, 2, 4, 6, T};
    selected.put(bad, keep);
    CUDA(kv_ext_commit_layers(layers, d_steps.ptr, T, accepted.ptr, stream, selected.ptr));
    stream.sync();
    const auto rejected = cache.state.get_one();
    CHECK(rejected.status == static_cast<uint32_t>(KvExtStatus::InvalidAppend) &&
          rejected.committed_end == base && rejected.epoch == staged.epoch);
    cache.state.put(&staged, 1);
    selected.put(path, keep);
    CUDA(kv_ext_commit_layers(layers, d_steps.ptr, T, accepted.ptr, stream, selected.ptr));
    stream.sync();
    for (int i = 0; i < keep; ++i) {
        if (path[i] == i) continue;
        for (auto* plane : {&k, &v})
            std::copy_n(plane->begin() + (base + path[i]) * stride, stride,
                        plane->begin() + (base + i) * stride);
    }
    verify_exact(cache, k, v, base + keep, 3);

    // Refill the rejected suffix, reseal, and compare with a fresh canonical
    // append. In particular, zero-tail seals must not retain rejected siblings.
    kc.put(k.data(), k.size());
    vc.put(v.data(), v.size());
    const auto offset = (base + keep) * stride;
    eager_append(cache, {base + keep, end, 3}, {kc.ptr + offset, vc.ptr + offset}, stream);
    Cache fresh(end, tail, 128, 16, stream, format);
    eager_append(fresh, {0, end, 1}, {kc.ptr, vc.ptr}, stream);
    stream.sync();
    verify_exact(cache, k, v, end, 4);
    const size_t records = size_t{kv_ext_sealed_until(end, tail, 128) / 128} * records_per_group;
    if (records) {
        CHECK(!std::memcmp(cache.kr.get().data(), fresh.kr.get().data(), records * cache.host.record_bytes));
        CHECK(!std::memcmp(cache.vr.get().data(), fresh.vr.get().data(), records * kvarn_v_record_bytes(cache.host)));
    }
    std::printf("tree: tail=%u end=%u ancestors=%d cancel=ok keep=%d reseal=ok\n", tail, end, T, keep);
}
#endif

static void stage_commit_parity(const Stream& stream) {
    // A context-sized tail needs only one physical row per position. Commit
    // two layers in a graph, then inject a bad pending bound in the last one.
    constexpr uint32_t end = 128;
    Cache a(end, end, 128, 16, stream), b(end, end, 128, 0, stream, KvExtFormat::K8V4);
    CHECK(a.ring_rows == end && b.ring_rows == end);
    const auto k = input(end, true), v = input(end, false);
    Buffer<uint16_t> kc(k.size()), vc(v.size());
    kc.put(k.data(), k.size());
    vc.put(v.data(), v.size());
    Buffer<int32_t> step(1), accepted(1), status(1);
    const int32_t zero = 0, keep = end - 1;
    step.put(&zero, 1);
    accepted.put(&keep, 1);
    KvExtCommitLayers layers{};
    CUDA(kv_ext_commit_layers(layers, step.ptr, end, accepted.ptr, stream));
    layers.count = 2;
    layers.desc[0] = a.desc.ptr;
    layers.desc[1] = b.desc.ptr;
    layers.current[0] = {kc.ptr, vc.ptr};
    layers.current[1] = {vc.ptr, kc.ptr};
    KvExtStatusSources sources{};
    sources.count = 2;
    sources.state[0] = a.state.ptr;
    sources.state[1] = b.state.ptr;
    sources.layer[0] = 3;
    sources.layer[1] = 7;
    stream.sync();
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA(kv_ext_commit_layers(layers, step.ptr, end, accepted.ptr, stream));
    CUDA(kv_ext_collect_status(sources, status.ptr, stream));
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    CUDA(kv_ext_prepare_host(a.desc.ptr, {0, end, 1}, stream));
    CUDA(kv_ext_prepare_host(b.desc.ptr, {0, end, 1}, stream));
    CUDA(cudaGraphLaunch(executable, stream));
    stream.sync();
    CHECK(status.get_one() == 0);
    verify_exact(a, k, v, keep, 2);
    verify_exact(b, v, k, keep, 2);

    CUDA(kv_ext_state_reset(a.state.ptr, stream));
    CUDA(kv_ext_state_reset(b.state.ptr, stream));
    CUDA(kv_ext_prepare_host(a.desc.ptr, {0, end, 3}, stream));
    CUDA(kv_ext_prepare_host(b.desc.ptr, {0, 1, 3}, stream));
    CUDA(kv_ext_collect_status(sources, status.ptr, stream));
    stream.sync();
    CHECK(status.get_one() == 0);
    CUDA(cudaGraphLaunch(executable, stream));
    cudaEvent_t done{};
    CUDA(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    CUDA(cudaEventRecord(done, stream));
    CUDA(cudaEventSynchronize(done));
    CHECK(status.get_one() == 8);
    CHECK(b.state.get_one().status == static_cast<uint32_t>(KvExtStatus::InvalidAppend));
    CHECK(b.state.get_one().committed_end == 0 && b.state.get_one().epoch == 3);
    // Layer commits are independent. A valid first layer does not make the
    // prefix usable when another layer reports a sticky failure.
    verify_exact(a, k, v, keep, 4);
    CUDA(kv_ext_prepare_host(b.desc.ptr, {0, end, 3}, stream));
    CUDA(kv_ext_commit_window(b.desc.ptr, layers.current[1], step.ptr, end, accepted.ptr, stream));
    CUDA(kv_ext_collect_status(sources, status.ptr, stream));
    stream.sync();
    const auto failed = b.state.get_one();
    CHECK(status.get_one() == 8 && failed.status == static_cast<uint32_t>(KvExtStatus::InvalidAppend));
    CHECK(failed.committed_end == 0 && failed.pending_end == 1 && failed.epoch == 3);

    // Reuse the same graph with different data so stale ring rows cannot pass.
    kc.put(v.data(), v.size());
    vc.put(k.data(), k.size());
    CUDA(kv_ext_state_reset(a.state.ptr, stream));
    CUDA(kv_ext_state_reset(b.state.ptr, stream));
    CUDA(kv_ext_prepare_host(a.desc.ptr, {0, end, 5}, stream));
    CUDA(kv_ext_prepare_host(b.desc.ptr, {0, end, 4}, stream));
    CUDA(cudaGraphLaunch(executable, stream));
    stream.sync();
    CHECK(status.get_one() == 0);
    verify_exact(a, v, k, keep, 6);
    verify_exact(b, k, v, keep, 5);
    CUDA(cudaEventDestroy(done));
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
}

static void fused_window_parity(const Stream& stream, KvExtFormat format) {
    constexpr int end = 416, rows = 12, cut = 3;
    const auto k = input(end, true), v = input(end, false);
    Buffer<uint16_t> seed_k(k.size()), seed_v(v.size()), current_k(rows * stride), current_v(rows * stride);
    Buffer<float> k_fp(rows * stride), v_fp(rows * stride);
    Buffer<int32_t> steps(rows * kStepCount), accepted(1), status(1);
    Buffer<KvExtAppend> append(1);
    Buffer<KvExtQuerySrc> query(1);
    seed_k.put(k.data(), k.size());
    seed_v.put(v.data(), v.size());
    const KvExtCurrent current{current_k.ptr, current_v.ptr};

    // The first window commits across a seal. The second rejects the
    // suffix that would have made its provisional seal authoritative.
    for (const int32_t start : {253, 380}) {
        Cache cache(start + rows, 128, 128, 16, stream, format);
        eager_append(cache, {0, static_cast<uint32_t>(start), 1}, {seed_k.ptr, seed_v.ptr}, stream);
        stream.sync();
        std::vector<float> k_input(rows * stride), v_input(rows * stride);
        for (size_t i = 0; i < k_input.size(); ++i) {
            k_input[i] = f32_from_f16(k[start * stride + i]);
            v_input[i] = f32_from_f16(v[start * stride + i]);
        }
        k_fp.put(k_input.data(), k_input.size());
        v_fp.put(v_input.data(), v_input.size());
        steps.put(&start, 1);
        const int32_t keep = start == 253 ? 8 : 2;
        accepted.put(&keep, 1);
        CHECK(kv_ext_prepare_window(cache.desc.ptr, append.ptr, query.ptr, current, steps.ptr, rows, rows,
                                    nullptr, nullptr, stream) == cudaErrorInvalidValue);
        CHECK(kv_ext_prepare_window(cache.desc.ptr, append.ptr, query.ptr, current, steps.ptr, rows, rows + 1,
                                    nullptr, nullptr, stream, true) == cudaErrorInvalidValue);
        CUDA(kv_ext_prepare_window(cache.desc.ptr, append.ptr, query.ptr, current, steps.ptr, rows, 0,
                                   k_fp.ptr, v_fp.ptr, stream, true, start));
        stream.sync();
        const auto rotated_k = current_k.get(), rotated_v = current_v.get();
        for (int row = 0; row < rows * heads; ++row) {
            float expected_k[dim], expected_v[dim];
            fwht256_cpu_ref(k_input.data() + row * dim, expected_k);
            fwht256_cpu_ref(v_input.data() + row * dim, expected_v);
            for (uint32_t i = 0; i < dim; ++i) {
                CHECK(rotated_k[row * dim + i] == f16_from_f32(expected_k[i]));
                CHECK(rotated_v[row * dim + i] == f16_from_f32(expected_v[i]));
            }
        }
        CUDA(kv_ext_prepare_window(cache.desc.ptr, append.ptr, query.ptr, current, steps.ptr, cut, 0,
                                   k_fp.ptr, v_fp.ptr, stream));
        CUDA(kvarn_seal_eligible_dev(cache.desc.ptr, append.ptr, current, heads, dim, cut, stream, format));
        CUDA(kv_ext_prepare_window(cache.desc.ptr, append.ptr, query.ptr, current, steps.ptr, rows, cut,
                                   k_fp.ptr + cut * stride, v_fp.ptr + cut * stride, stream));
        CUDA(kvarn_seal_eligible_dev(cache.desc.ptr, append.ptr, current, heads, dim, rows, stream, format, cut));
        stream.sync();
        Cache reference(start + rows, 128, 128, 16, stream, format);
        eager_append(reference, {0, static_cast<uint32_t>(start + rows), 1}, {seed_k.ptr, seed_v.ptr}, stream);
        stream.sync();
        CHECK(reference.kr.get() == cache.kr.get() && reference.vr.get() == cache.vr.get());
        CHECK(query.get_one().step == steps.ptr + cut * kStepCount);
        CHECK(query.get_one().current_rows == rows);
        CHECK(std::equal(k.begin() + start * stride, k.begin() + (start + rows) * stride, current_k.get().begin()));
        CHECK(std::equal(v.begin() + start * stride, v.begin() + (start + rows) * stride, current_v.get().begin()));
        CUDA(kv_ext_commit_window(cache.desc.ptr, current, steps.ptr, rows, accepted.ptr, stream));
        stream.sync();
        verify_exact(cache, k, v, start + keep, 3);

        // Reusing the old step against the advanced state must fail without
        // advancing the end or epoch. The consolidated result names that layer.
        CUDA(kv_ext_commit_window(cache.desc.ptr, current, steps.ptr, rows, accepted.ptr, stream));
        KvExtStatusSources sources{};
        sources.count = 1;
        sources.state[0] = cache.state.ptr;
        sources.layer[0] = 7;
        CUDA(kv_ext_collect_status(sources, status.ptr, stream));
        stream.sync();
        CHECK(status.get_one() == 8);
        CHECK(cache.state.get_one().committed_end == start + keep && cache.state.get_one().epoch == 3);
    }
}

static void prompt_position_parity(const Stream& stream) {
    // A state-only chunk has no attention launch to catch a stale position.
    // Stage a long first chunk and a partial second one on the same stream,
    // then submit a step matching the device frontier but not the host start.
    constexpr uint32_t rows = 1024, end = rows + 17;
    const auto k = input(end, true), v = input(end, false);
    std::vector<float> keys(k.size()), values(v.size());
    for (size_t i = 0; i < k.size(); ++i) {
        keys[i] = f32_from_f16(k[i]);
        values[i] = f32_from_f16(v[i]);
    }
    Buffer<float> k_fp(k.size()), v_fp(v.size());
    k_fp.put(keys.data(), keys.size());
    v_fp.put(values.data(), values.size());
    Buffer<uint16_t> ck(rows * stride), cv(rows * stride);
    const KvExtCurrent current{ck.ptr, cv.ptr};
    Buffer<KvExtAppend> append(1);
    Buffer<KvExtQuerySrc> query(1);
    const int32_t starts[] = {0, rows, end};
    Buffer<int32_t> steps(3);
    steps.put(starts, 3);
    Cache cache(end + 1, 128, 128, 0, stream, KvExtFormat::K8V4);
    auto run = [&](int index, uint32_t pos, uint32_t n) {
        const size_t offset = starts[index] == end ? 0 : starts[index] * stride;
        CUDA(kv_ext_prepare_window(cache.desc.ptr, append.ptr, query.ptr, current, steps.ptr + index, n, 0,
                                   k_fp.ptr + offset, v_fp.ptr + offset, stream, false, pos));
        CUDA(kv_ext_commit_exact_dev(cache.desc.ptr, append.ptr, current, stride, n, stream, cache.ring_rows));
        CUDA(kv_ext_publish_dev(cache.desc.ptr, append.ptr, stream));
    };
    run(0, 0, rows);
    run(1, rows, end - rows);
    stream.sync();
    verify_exact(cache, k, v, end, 3);
    run(2, end - 1, 1);
    stream.sync();
    const auto failed = cache.state.get_one();
    CHECK(failed.status == static_cast<uint32_t>(KvExtStatus::InvalidAppend));
    CHECK(failed.committed_end == end && failed.epoch == 3);
}

__global__ void classify_sources(const KvExtDesc* desc, const int32_t* positions,
                                 KvExtSource* sources) {
    const uint32_t candidates[] = {1, 128, 256, 257, 384, 385, 386, 400};
    const uint32_t lane = threadIdx.x;
    sources[lane] = kv_ext_classify(*desc, 386, candidates[lane], 384, 3, 257, 256, positions);
}

static void classifier_parity(const Stream& stream, KvExtFormat format) {
    Cache cache(512, 128, 128, 16, stream, format);
    Buffer<KvExtSource> sources(8);
    Buffer<int32_t> map(3);
    const int32_t positions[] = {2, -1, 0};
    map.put(positions, std::size(positions));
    classify_sources<<<1, 8, 0, stream>>>(cache.desc.ptr, map.ptr, sources.ptr);
    CUDA(cudaGetLastError());
    stream.sync();
    using Kind = KvExtSourceKind;
    constexpr KvExtSource expected[] = {{Kind::Sealed, 0}, {Kind::Sealed, 1}, {Kind::ErrorMissing, 0},
        {Kind::Ring, 257}, {Kind::Current, 2}, {Kind::ErrorMissing, 0}, {Kind::Current, 0},
        {Kind::ErrorMissing, 0}};
    const auto actual = sources.get();
    for (size_t i = 0; i < actual.size(); ++i) {
        CHECK(actual[i].kind == expected[i].kind && actual[i].index == expected[i].index);
    }
}

static void schedule_parity(const Stream& stream, uint32_t bits) {
    const auto format = kv_ext_kvarn_format_for_bits(bits);
    constexpr uint32_t end = 1025, tail = 128;
    const auto k = input(end, true), v = input(end, false);
    Buffer<uint16_t> kc(k.size()), vc(v.size());
    kc.put(k.data(), k.size());
    vc.put(v.data(), v.size());
    Cache batch(end, tail, 128, 16, stream, format);
    eager_append(batch, {0, end, 1}, {kc.ptr, vc.ptr}, stream);
    stream.sync();
    verify_exact(batch, k, v, end, 2);
    const uint32_t sealed = kv_ext_sealed_until(end, tail, 128);
    const auto expected_k = verify_plane(batch.kr, 0, sealed, 16, true, stream, format);
    const auto expected_v = verify_plane(batch.vr, 0, sealed, 16, false, stream, format);

    for (uint32_t chunk : {1u, 128u, 512u, 173u}) {
        Cache split(end, tail, 128, 16, stream, format);
        uint32_t epoch = 1;
        for (uint32_t pos = 0; pos < end; pos += chunk, ++epoch) {
            eager_append(split, {pos, std::min(end, pos + chunk), epoch},
                         {kc.ptr + pos * stride, vc.ptr + pos * stride}, stream);
        }
        stream.sync();
        verify_exact(split, k, v, end, epoch);
        CHECK(expected_k == split.kr.get());
        CHECK(expected_v == split.vr.get());
    }
}

static void long_prefill(const Stream& stream, KvExtFormat format) {
    constexpr uint32_t end = 4353, split = 4096, tail = 128;
    const auto k = input(end, true), v = input(end, false);
    Buffer<uint16_t> kc(k.size()), vc(v.size());
    kc.put(k.data(), k.size());
    vc.put(v.data(), v.size());
    Cache batch(end, tail, 128, 8, stream, format), chunks(end, tail, 128, 8, stream, format);
    eager_append(batch, {0, end, 1}, {kc.ptr, vc.ptr}, stream);
    eager_append(chunks, {0, split, 1}, {kc.ptr, vc.ptr}, stream);
    eager_append(chunks, {split, end, 2}, {kc.ptr + split * stride, vc.ptr + split * stride}, stream);
    stream.sync();
    verify_exact(batch, k, v, end, 2);
    verify_exact(chunks, k, v, end, 3);
    const auto expected_k = batch.kr.get(), expected_v = batch.vr.get();
    CHECK(expected_k == chunks.kr.get());
    CHECK(expected_v == chunks.vr.get());
}

static void graph_and_reset(const Stream& stream) {
    constexpr uint32_t end = 385, max_rows = 129;
    Cache cache(end, 0, 128, 8, stream);
    const auto k = input(end, true), v = input(end, false);
    Buffer<uint16_t> kc(max_rows * stride), vc(max_rows * stride);
    Buffer<KvExtAppend> params(1);
    stream.sync();
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA(kv_ext_prepare_dev(cache.desc.ptr, params.ptr, max_rows, stream));
    CUDA(kvarn_seal_eligible_dev(cache.desc.ptr, params.ptr, {kc.ptr, vc.ptr}, heads, dim, max_rows, stream));
    CUDA(kv_ext_commit_exact_dev(cache.desc.ptr, params.ptr, {kc.ptr, vc.ptr}, stride, max_rows, stream));
    CUDA(kv_ext_publish_dev(cache.desc.ptr, params.ptr, stream));
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&executable, graph, 0));

    uint32_t epoch = 1;
    uint32_t pos = 0;
    for (uint32_t next : {0u, 127u, 128u, 257u, 384u, end}) {
        const KvExtAppend append{pos, next, epoch++};
        params.put(&append, 1);
        kc.put(k.data() + pos * stride, (next - pos) * stride);
        vc.put(v.data() + pos * stride, (next - pos) * stride);
        CUDA(cudaGraphLaunch(executable, stream));
        stream.sync();
        verify_exact(cache, k, v, next, epoch);
        pos = next;
    }
    verify_plane(cache.kr, 0, 384, 8, true, stream);
    verify_plane(cache.vr, 0, 384, 8, false, stream);

    const KvExtAppend stale{end, end, epoch - 1};
    params.put(&stale, 1);
    CUDA(cudaGraphLaunch(executable, stream));
    stream.sync();
    const auto failed = cache.state.get_one();
    CHECK(failed.status == static_cast<uint32_t>(KvExtStatus::InvalidAppend));
    CHECK(failed.committed_end == end && failed.epoch == epoch && failed.pending_end == end);

    CUDA(kv_ext_state_reset(cache.state.ptr, stream));
    stream.sync();
    verify_exact(cache, k, v, 0, ++epoch);
    const KvExtAppend reuse{0, 1, epoch};
    params.put(&reuse, 1);
    kc.put(k.data(), stride);
    vc.put(v.data(), stride);
    CUDA(cudaGraphLaunch(executable, stream));
    stream.sync();
    verify_exact(cache, k, v, 1, epoch + 1);
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
}

static void journal_and_error(const Stream& stream, KvExtFormat format) {
    constexpr uint32_t start = 520, end = start + 512;
    // The append wraps onto the same live slots in both ring capacities.
    const auto k = input(end, true), v = input(end, false);
    Buffer<uint16_t> kc(k.size()), vc(v.size());
    kc.put(k.data(), k.size());
    vc.put(v.data(), v.size());
    Cache cache(end, 128, 128, kv_ext_is_kvarn(static_cast<uint32_t>(format)) ? 16 : 0, stream, format);
    CUDA(cudaMemsetAsync(cache.kt.ptr, 0, cache.ring_rows * stride * sizeof(uint16_t), stream));
    CUDA(cudaMemsetAsync(cache.vt.ptr, 0, cache.ring_rows * stride * sizeof(uint16_t), stream));
    eager_append(cache, {0, start, 1}, {kc.ptr, vc.ptr}, stream);
    stream.sync();
    verify_exact(cache, k, v, start, 2);
    const auto initial_k = cache.kt.get(), initial_v = cache.vt.get();

    Buffer<uint16_t> undo_k(cache.ring_rows * stride), undo_v(cache.ring_rows * stride);
    const KvExtJournal journal{undo_k.ptr, undo_v.ptr, cache.ring_rows};
    const KvExtAppend append{start, end, 2};
    CUDA(kv_ext_prepare_host(cache.desc.ptr, append, stream));
    CUDA(kv_ext_journal_save(cache.desc.ptr, append, journal, stride, stream));
    CUDA(kv_ext_commit_exact_host(cache.desc.ptr, append, {kc.ptr + start * stride, vc.ptr + start * stride},
                                 stride, stream));
    stream.sync();
    CHECK(cache.kt.get() != initial_k && cache.vt.get() != initial_v);
    const auto pending = cache.state.get_one();
    CHECK(pending.committed_end == start && pending.pending_end == end);
    CHECK(!pending.status && pending.epoch == 2);

    // Model a later layer's failure after this layer has overwritten its ring.
    Buffer<float> broken(1);
    const float inf = std::numeric_limits<float>::infinity();
    broken.put(&inf, 1);
    CUDA(kv_ext_stage_fp16_from_fp32(cache.state.ptr, broken.ptr, broken.ptr, kc.ptr, vc.ptr, 1, stream));
    CUDA(kv_ext_publish_host(cache.desc.ptr, append, stream));
    CUDA(kv_ext_journal_restore(cache.desc.ptr, append, journal, stride, stream));
    stream.sync();
    CHECK(cache.kt.get() == initial_k && cache.vt.get() == initial_v);
    const auto after = cache.state.get_one();
    auto expected = pending;
    expected.status = static_cast<uint32_t>(KvExtStatus::NonFinite);
    CHECK(std::memcmp(&after, &expected, sizeof(after)) == 0);

    // No valid FP16 record can be produced from a nonfinite tile.
    Cache invalid(128, 0, 0, 8, stream);
    std::vector<uint16_t> bad(k.begin(), k.begin() + 128 * stride);
    bad[75] = 0x7e00;
    kc.put(bad.data(), bad.size());
    eager_append(invalid, {0, 128, 1}, {kc.ptr, vc.ptr}, stream);
    stream.sync();
    const auto invalid_state = invalid.state.get_one();
    CHECK(invalid_state.committed_end == 0 && invalid_state.sealed_until == 0 && invalid_state.epoch == 1);
    CHECK(invalid_state.status == static_cast<uint32_t>(KvExtStatus::NonFinite));
}

static void width_parity(const Stream& stream) {
    constexpr uint32_t rows = 512;
    const auto k = input(rows, true), v = input(rows, false);
    Buffer<uint16_t> kc(k.size()), vc(v.size());
    kc.put(k.data(), k.size());
    vc.put(v.data(), v.size());
    Buffer<KvExtAppend> params(1);
    const KvExtAppend append{0, rows, 1};
    params.put(&append, 1);
    std::vector<KvExtFormat> formats;
    for (uint32_t k_bits = 2; k_bits <= 8; ++k_bits) {
        for (uint32_t v_bits = 2; v_bits <= 8; ++v_bits) {
            if (kv_ext_kvarn_pair_compiled(k_bits, v_bits))
                formats.push_back(kv_ext_kvarn_format_for_pair(k_bits, v_bits));
        }
    }
    for (const auto format : formats) {
        const auto id = static_cast<uint32_t>(format);
        const KvExtCurrent current{kc.ptr, vc.ptr};
        Cache host(rows, 0, 128, 16, stream, format);
        eager_append(host, append, current, stream);
        stream.sync();
        CHECK(host.state.get_one().status == 0);
        const auto expected_k = verify_plane(host.kr, 0, rows, 16, true, stream, format);
        const auto expected_v = verify_plane(host.vr, 0, rows, 16, false, stream, format);

        Cache device(rows, 0, 128, 16, stream, format);
        CUDA(kv_ext_prepare_dev(device.desc.ptr, params.ptr, rows, stream));
        CUDA(kvarn_seal_eligible_dev(device.desc.ptr, params.ptr, current, heads, dim, rows, stream, format));
        CUDA(kv_ext_commit_exact_dev(device.desc.ptr, params.ptr, current, stride, rows, stream, device.ring_rows));
        CUDA(kv_ext_publish_dev(device.desc.ptr, params.ptr, stream));
        stream.sync();
        CHECK(device.state.get_one().committed_end == rows && device.state.get_one().status == 0);
        CHECK(expected_k == device.kr.get() && expected_v == device.vr.get());

        Cache split(rows, 0, 128, 16, stream, format);
        uint32_t pos = 0, epoch = 1;
        for (uint32_t end : {127u, 257u, rows}) {
            eager_append(split, {pos, end, epoch++}, {kc.ptr + pos * stride, vc.ptr + pos * stride}, stream);
            pos = end;
        }
        stream.sync();
        verify_exact(split, k, v, rows, epoch);
        CHECK(expected_k == split.kr.get() && expected_v == split.vr.get());

        for (uint16_t invalid : {uint16_t{0x7c00}, uint16_t{0x7e00}}) {
            const auto source = invalid == 0x7c00 ? kc.ptr : vc.ptr;
            CUDA(cudaMemcpy(source + stride, &invalid, sizeof(invalid), cudaMemcpyHostToDevice));
            Cache bad(rows, 0, 128, 16, stream, format);
            eager_append(bad, append, current, stream);
            stream.sync();
            const auto state = bad.state.get_one();
            CHECK(state.status == static_cast<uint32_t>(KvExtStatus::NonFinite) && state.committed_end == 0);
            const auto* original = invalid == 0x7c00 ? k.data() : v.data();
            CUDA(cudaMemcpy(source + stride, original + stride, sizeof(invalid), cudaMemcpyHostToDevice));
        }
        Cache malformed(rows, 0, 128, 16, stream, format);
        auto desc = malformed.host;
        desc.record_bytes += 256;
        malformed.desc.put(&desc, 1);
        CUDA(kv_ext_prepare_host(malformed.desc.ptr, append, stream));
        stream.sync();
        CHECK(malformed.state.get_one().status == static_cast<uint32_t>(KvExtStatus::InvalidAppend));
        std::printf("KVarN %u/%u CPU/CUDA record and reconstruction parity passed, host/device seal and NaN/Inf rejection\n",
                    kv_ext_kvarn_k_bits(id), kv_ext_kvarn_v_bits(id));
    }
}

static void benchmark(const Stream& stream, const char* name) {
    constexpr uint32_t rows = 65536;
    const auto k = input(rows, true), v = input(rows, false);
    Buffer<uint16_t> kc(k.size()), vc(v.size());
    kc.put(k.data(), k.size());
    vc.put(v.data(), v.size());
    cudaEvent_t start{}, stop{};
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    constexpr uint32_t iterations = 16;
    for (uint32_t bits = 2; bits <= 8; ++bits) {
        std::array<std::unique_ptr<Cache>, 10> layers;
        for (auto& layer : layers) layer = std::make_unique<Cache>(
            rows, 0, 128, iterations, stream, kv_ext_kvarn_format_for_bits(bits));
        const KvExtAppend append{0, rows, 1};
        for (auto& layer : layers) CUDA(kv_ext_prepare_host(layer->desc.ptr, append, stream));
        const auto seal_all = [&] {
            for (auto& layer : layers) {
                CUDA(kvarn_seal_eligible_host(layer->desc.ptr, append, {kc.ptr, vc.ptr}, heads, dim, 0, stream, kv_ext_kvarn_format_for_bits(bits)));
            }
        };
        seal_all();
        stream.sync();
        for (unsigned trial = 0; trial < 3; ++trial) {
            CUDA(cudaEventRecord(start, stream));
            seal_all();
            CUDA(cudaEventRecord(stop, stream));
            CUDA(cudaEventSynchronize(stop));
            float ms = 0;
            CUDA(cudaEventElapsedTime(&ms, start, stop));
            std::printf("%s kvarn%u: I=%u, 512 groups x 10 layers, trial %u: %.6f ms\n",
                        name, bits, iterations, trial + 1, ms);
        }
        for (const auto& layer : layers) CHECK(layer->state.get_one().status == 0);
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
}

template<class Launch>
static void time_window_operation(const char* label, const Stream& stream, Launch launch) {
    constexpr int repeats = 200;
    cudaEvent_t start{}, stop{};
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    launch();
    CUDA(cudaEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) launch();
    CUDA(cudaEventRecord(stop, stream));
    CUDA(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms, start, stop));
    std::printf("%-30s %8.3f us\n", label, ms * 1000 / repeats);
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
}

static void benchmark_window_operations(const Stream& stream) {
    constexpr int32_t pos = 380, rows = 2;
    Cache cache(512, 128, 128, 16, stream);
    Buffer<uint16_t> k_seed(pos * stride), v_seed(pos * stride);
    const auto k_in = input(pos, true), v_in = input(pos, false);
    k_seed.put(k_in.data(), k_in.size());
    v_seed.put(v_in.data(), v_in.size());
    eager_append(cache, {0, pos, 1}, {k_seed.ptr, v_seed.ptr}, stream);
    stream.sync();

    Buffer<float> k_fp(rows * stride), v_fp(rows * stride);
    std::vector<float> k_live(rows * stride), v_live(rows * stride);
    for (uint32_t i = 0; i < rows * stride; ++i) {
        k_live[i] = f32_from_f16(fixture(pos + i / stride, i % stride, true));
        v_live[i] = f32_from_f16(fixture(pos + i / stride, i % stride, false));
    }
    k_fp.put(k_live.data(), k_live.size());
    v_fp.put(v_live.data(), v_live.size());
    Buffer<uint16_t> k(rows * stride), v(rows * stride);
    Buffer<KvExtAppend> append(1);
    Buffer<KvExtQuerySrc> query(1);
    Buffer<int32_t> step(1);
    step.put(&pos, 1);
    const KvExtCurrent current{k.ptr, v.ptr};
    auto stage = [&] {
        CUDA(kv_ext_stage_fp16_from_fp32(cache.state.ptr, k_fp.ptr, v_fp.ptr, k.ptr, v.ptr, rows * stride, stream));
    };
    auto bind = [&] {
        CUDA(kv_ext_bind_step(cache.desc.ptr, append.ptr, query.ptr, current, step.ptr, rows, nullptr, 0, stream));
    };
    auto prepare = [&] { CUDA(kv_ext_prepare_dev(cache.desc.ptr, append.ptr, rows, stream)); };
    time_window_operation("FP16 stage", stream, stage);
    time_window_operation("bind device step", stream, bind);
    time_window_operation("prepare device range", stream, prepare);
    time_window_operation("seal, inactive", stream, [&] {
        CUDA(kvarn_seal_eligible_dev(cache.desc.ptr, append.ptr, current, heads, dim, rows, stream));
    });
    time_window_operation("stage + bind + prepare", stream, [&] { stage(); bind(); prepare(); });
    time_window_operation("fused stage + bind + prepare", stream, [&] {
        CUDA(kv_ext_prepare_window(cache.desc.ptr, append.ptr, query.ptr, current, step.ptr, rows, 0,
                                   k_fp.ptr, v_fp.ptr, stream));
    });
    Buffer<float> rotated_k(rows * stride), rotated_v(rows * stride);
    time_window_operation("two rotations + stage + bind + prepare", stream, [&] {
        fwht256_cuda(k_fp.ptr, rotated_k.ptr, rows * heads, stream.handle);
        fwht256_cuda(v_fp.ptr, rotated_v.ptr, rows * heads, stream.handle);
        CUDA(kv_ext_stage_fp16_from_fp32(cache.state.ptr, rotated_k.ptr, rotated_v.ptr, k.ptr, v.ptr, rows * stride, stream));
        bind();
        prepare();
    });
    time_window_operation("fused rotate + stage + bind + prepare", stream, [&] {
        CUDA(kv_ext_prepare_window(cache.desc.ptr, append.ptr, query.ptr, current, step.ptr, rows, 0,
                                   k_fp.ptr, v_fp.ptr, stream, true));
    });
    time_window_operation("exact commit copy", stream, [&] {
        CUDA(kv_ext_commit_exact_dev(cache.desc.ptr, append.ptr, current, stride, rows, stream));
    });

    const auto status = cache.state.get_one();
    KvExtState* host_state = nullptr;
    CUDA(cudaMallocHost(&host_state, sizeof(status)));
    std::memcpy(host_state, &status, sizeof(status));
    auto rewind = [&] {
        CUDA(cudaMemcpyAsync(cache.state.ptr, host_state, sizeof(status), cudaMemcpyHostToDevice, stream));
    };
    time_window_operation("commit sequence + rewind", stream, [&] {
        CUDA(kv_ext_bind_step(cache.desc.ptr, append.ptr, nullptr, current, step.ptr, rows, nullptr, 0, stream));
        prepare();
        CUDA(kv_ext_commit_exact_dev(cache.desc.ptr, append.ptr, current, stride, rows, stream));
        CUDA(kv_ext_publish_dev(cache.desc.ptr, append.ptr, stream));
        rewind();
    });
    time_window_operation("fused commit + rewind", stream, [&] {
        CUDA(kv_ext_commit_window(cache.desc.ptr, current, step.ptr, rows, nullptr, stream));
        rewind();
    });
    CUDA(cudaFreeHost(host_state));
    CHECK(cache.state.get_one().status == 0);

    const auto shape = qsa_real_shapes();
    const uint32_t dead_count = static_cast<uint32_t>(shape.idx_dim);
    const uint32_t tail_count = static_cast<uint32_t>((shape.idx_block - 1) * dead_count);
    Buffer<float> tail(tail_count), tail_copy(tail_count), dead(dead_count), dead_copy(dead_count);
    Buffer<int32_t> block(1), block_copy(1);
    CUDA(cudaMemsetAsync(tail.ptr, 0, tail_count * sizeof(float), stream));
    CUDA(cudaMemsetAsync(dead.ptr, 0, dead_count * sizeof(float), stream));
    CUDA(cudaMemsetAsync(block.ptr, 0, sizeof(int32_t), stream));
#if !defined(STRATA_KV_EXT_STANDALONE_TEST)
    time_window_operation("indexer snapshots", stream, [&] {
        copy_from_mapped(tail_copy.ptr, tail.ptr, tail_count, stream.handle);
        CUDA(cudaMemcpyAsync(dead_copy.ptr, dead.ptr, dead_count * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA(cudaMemcpyAsync(block_copy.ptr, block.ptr, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    });
#endif
    time_window_operation("fused indexer snapshot", stream, [&] {
        CUDA(kv_ext_snapshot_indexer(tail_copy.ptr, tail.ptr, tail_count, dead_copy.ptr, dead.ptr,
                                     dead_count, block_copy.ptr, block.ptr, stream));
    });

    constexpr int layers = 10;
    Buffer<KvExtState> state(layers);
    CUDA(cudaMemsetAsync(state.ptr, 0, layers * sizeof(KvExtState), stream));
    int32_t* statuses = nullptr;
    int32_t* mapped_status = nullptr;
    CUDA(cudaHostAlloc(&statuses, layers * sizeof(int32_t), cudaHostAllocMapped));
    CUDA(cudaHostGetDevicePointer(&mapped_status, statuses, 0));
    KvExtStatusSources sources{};
    sources.count = layers;
    for (int i = 0; i < layers; ++i) {
        sources.state[i] = state.ptr + i;
        sources.layer[i] = i * 4;
    }
    time_window_operation("ten layer status copies", stream, [&] {
        for (int i = 0; i < layers; ++i)
            CUDA(cudaMemcpyAsync(statuses + i, &state.ptr[i].status, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    });
    time_window_operation("consolidated stage status", stream,
                          [&] { CUDA(kv_ext_collect_status(sources, mapped_status, stream)); });
    CUDA(cudaFreeHost(statuses));

    // At end 384, [128,256) is newly eligible and comes entirely from the ring.
    constexpr uint32_t sealing_rows = 4;
    CUDA(kv_ext_bind_step(cache.desc.ptr, append.ptr, query.ptr, current, step.ptr, sealing_rows, nullptr, 0, stream));
    CUDA(kv_ext_prepare_dev(cache.desc.ptr, append.ptr, sealing_rows, stream));
    time_window_operation("seal, active", stream, [&] {
        CUDA(kvarn_seal_eligible_dev(cache.desc.ptr, append.ptr, current, heads, dim, sealing_rows, stream));
    });
    CHECK(cache.state.get_one().status == 0);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp device{};
    CUDA(cudaGetDeviceProperties(&device, 0));
    CHECK(device.major * 10 + device.minor >= 75);
    for (uint32_t bits = 2; bits <= 8; ++bits) {
        cudaFuncAttributes attributes{};
        CUDA(kvarn_seal_attributes(&attributes, bits));
        CHECK(attributes.sharedSizeBytes >= 34816 && attributes.sharedSizeBytes <= 48 * 1024);
        CHECK(attributes.maxThreadsPerBlock >= 512 && attributes.localSizeBytes == 0);
        std::printf("%s sm_%d%d kvarn%u: seal sharedSizeBytes=%zu numRegs=%d localSizeBytes=%zu\n",
                    device.name, device.major, device.minor, bits, attributes.sharedSizeBytes,
                    attributes.numRegs, attributes.localSizeBytes);
    }
    Stream stream;
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        benchmark(stream, device.name);
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-window") == 0) {
        benchmark_window_operations(stream);
        return 0;
    }
    CHECK(argc == 1 || (argc == 2 && std::strcmp(argv[1], "--sanitizer") == 0));
    width_parity(stream);
    stage_and_fwht(stream);
#if defined(STRATA_HAS_KV_EXT) && !defined(STRATA_KV_EXT_STANDALONE_TEST)
    fused_query_parity(stream);
    staged_gdn_parity(stream);
    for (uint32_t tail : {0u, 128u, 512u, 1920u, 2048u}) tree_window_parity(stream, tail, 2048);
    tree_window_parity(stream, 128, 136);
    for (unsigned k : {4u, 6u}) {
        const unsigned v = 10 - k;
        if (kv_ext_kvarn_pair_compiled(k, v))
            tree_window_parity(stream, 0, 2048, kv_ext_kvarn_format_for_pair(k, v));
    }
#endif
    prompt_position_parity(stream);
    stage_commit_parity(stream);
    const bool sanitizer = argc == 2;
    for (uint32_t bits = 2; bits <= 8; ++bits) {
        const auto format = kv_ext_kvarn_format_for_bits(bits);
        fused_window_parity(stream, format);
        classifier_parity(stream, format);
        journal_and_error(stream, format);
        if (!sanitizer || bits == 4) {
            schedule_parity(stream, bits);
            long_prefill(stream, format);
        }
    }
    graph_and_reset(stream);
    journal_and_error(stream, KvExtFormat::K8V4);
    std::puts("Precision Tail CUDA state, graph, journal, transform and KVarN parity passed");
}
