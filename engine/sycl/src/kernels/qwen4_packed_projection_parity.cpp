#include "../qwen4_bmg.hpp"
#include "b60_mtp_q8_cache.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "qwen4_moe_down.hpp"
#include "qwen4_ple_window.hpp"
#include "qwen4_qsa_prepare.hpp"
#include "qwen4_output_prefetch.hpp"
#include "../core/qwen4_tree_gdn.hpp"
#include "qwen4_tree.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/bf16_gemv.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <random>
#include <vector>

namespace k = strata::kernels;

// Independent scalar check for a 2048-element projection. Accumulate adjacent
// pairs in channel order, then reduce each group of 32 and the eight results.
static float projection_reference(const float* input, const uint16_t* weights) {
    float partial[256]{};
    for (int i = 0; i < 2048; ++i) {
        const float weight = std::bit_cast<float>(uint32_t(weights[i]) << 16);
        const int position = (i / 2) % 256;
        partial[position] = std::fma(weight, input[i], partial[position]);
    }
    auto sum = [](float* values, int count) {
        for (int half = count / 2; half; half /= 2)
            for (int i = 0; i < half; ++i) values[i] += values[i + half];
        return values[0];
    };
    float stripes[8];
    for (int i = 0; i < 8; ++i) stripes[i] = sum(partial + 32 * i, 32);
    return sum(stripes, 8);
}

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
    q.memset(panel, 0x58, k::qwen4_output::code_bytes);
    auto run = [&](int n, int limit, const uint8_t* codes = nullptr) {
        return k::qwen4_qsa_gated(query, pool, ids, steps, limit, shape, fused, gate, got, n, &q, codes);
    };
    bool ok = !run(1, cap) && !run(rows, cap - 1);
    const auto* values = pool.v_q;
    pool.v_q = nullptr;
    ok = ok && !run(rows, cap);
    pool.v_q = values;
    for (int n = 2; n <= rows && ok; ++n) {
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
        if (ok) {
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
    for (int n = 2; n <= columns; ++n) {
        for (int check = 0; check < 3; ++check) {
            strata::qwen4_bmg::resident_serving.store(check != 0, std::memory_order_relaxed);
            q.fill(out, 17.f, ref.size());
            k::b60_mtp_q8_multi_soa_probe(w, check == 2 ? other + 4 : aligned, out, inner, rows, n, &q);
            q.memcpy(got.data(), out, got.size() * sizeof(float)).wait_and_throw();
            if (!check) ref = got;
            const auto end = got.begin() + n * rows;
            if (std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) ||
                !std::all_of(got.begin(), end, [](float y) { return std::isfinite(y); }) ||
                !std::all_of(end, got.end(), [](float y) { return y == 17.f; })) {
                std::fprintf(stderr, "Q8 SoA mismatch %d x %d, tokens %d, case %d\n", inner, rows, n, check);
                same = false;
            }
        }
    }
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
    k::b60_build_dense_q8_caches();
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
    k::b60_release_dense_q8_caches();
    sycl::free(decoded, q);
    sycl::free(dense, q);
    sycl::free(w, q);
    sycl::free(x, q);
    sycl::free(aligned, q);
    sycl::free(other, q);
    sycl::free(out, q);
    return same;
}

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
    for (int n = 2; n <= 8; ++n) {
        std::memset(results, 0xa5, 2 * sizeof(Result));
        auto& a = results[0];
        auto& b = results[1];
        a.error = b.error = 0;
        k::Qwen4SharedDown old_down{}, down{};
        k::Qwen4RoutePlan ref{slots, cache, nullptr, 64, a.plan, 64, &a.error};
        k::Qwen4RoutePlan plan{slots, cache, nullptr, 64, b.plan, 64, &b.error};
        k::Qwen4SharedRoute route{matrix, b.logits, b.ids, b.weights};
        k::bf16_gemv_fp32_mmvf_multi(x, width, matrix, a.logits, experts, width, experts, n, &q);
        k::native_router_plan_many(a.logits, a.ids, a.weights, n, ref, &q);
        const bool old_ok = k::qwen4_shared_prepare(x, xq, scalar, weights, weights + bytes, weights + 2 * bytes,
                                                    a.gate, a.up, a.image, a.scalar, n, old_down, &q);
        const bool ok = k::qwen4_route_shared_prepare(route, plan, x, xq, scalar, weights, weights + bytes, weights + 2 * bytes,
                                                      b.gate, b.up, b.image, b.scalar, n, down, &q);
        q.wait_and_throw();
        if (!old_ok || !ok || a.error || std::memcmp(&a, &b, sizeof(Result)) ||
            down.codes != old_down.codes || down.scales != old_down.scales ||
            down.activation != b.image || down.scalar != b.scalar) {
            std::fprintf(stderr, "Router and shared expert mismatch at width %d\n", n);
            equal = false;
        }
    }
    for (int i = 0; i < 3; ++i) k::native_q8_0_packed_unregister(weights + i * bytes);
    sycl::free(results, q);
    sycl::free(matrix, q);
    sycl::free(slots, q);
    sycl::free(cache, q);
    return equal;
}

// All five projections have independent, padded output planes. Compare
// the combined calls with the same resident weights read separately.
static bool check_qsa_projections(sycl::queue& q) {
    constexpr int width = 2048, pitch = 8, qrows = 8192, kvrows = 512;
    constexpr int total = qrows + kvrows * 2;
    constexpr int dims[] = {qrows, kvrows, kvrows};
    constexpr size_t outputs = (total + 128 + 512) * pitch + 32;
    const int device = int(dpct::get_device_id(q.get_device()));
    const size_t bytes = k::native_mmvq_weight_bytes(8, width, total);
    std::vector<uint8_t> raw(bytes);
    std::mt19937 rng(939);
    for (auto& v : raw) v = uint8_t(rng());
    for (size_t i = 0; i < bytes; i += 34) {
        const uint16_t bits = uint16_t(0x2400u + rng() % 0x1000u);
        std::memcpy(raw.data() + i, &bits, 2);
    }
    auto* packed = sycl::malloc_device<uint8_t>(bytes, q);
    auto* x = sycl::malloc_shared<float>(width * pitch, q);
    auto* xq = sycl::aligned_alloc_device<uint8_t>(64, k::native_q8_1_bytes(width, pitch) + 4, q);
    auto* index = sycl::malloc_shared<uint16_t>(640 * width, q);
    auto* a = sycl::malloc_shared<float>(outputs, q);
    auto* b = sycl::malloc_shared<float>(outputs, q);
    for (int i = 0; i < width * pitch; ++i) x[i] = float(int(rng() % 2049) - 1024) / 256.f;
    for (int i = 0; i < 640 * width; ++i)
        index[i] = uint16_t((rng() & 0x8000u) | (0x3980u + rng() % 0x400u));
    const size_t block = k::native_mmvq_weight_bytes(8, width, kvrows);
    const uint8_t* w[] = {packed, packed + bytes - 2 * block, packed + bytes - block};
    q.memcpy(packed, raw.data(), bytes);
    k::native_quantize_q8_1(x, xq, width, pitch, &q);
    q.wait_and_throw();
    const int koff = qrows * pitch, voff = koff + kvrows * pitch;
    const int ik = total * pitch, iq = ik + 128 * pitch;
    auto combined = [&](int n, const void* image) {
        return k::native_qwen4_qsa_qkv(w[0], w[1], w[2], image, b, b + koff, b + voff, n, &q);
    };
    bool same = !combined(4, xq);
    for (int i = 0; i < 3; ++i) k::b60_make_mtp_q8_cache(w[i], dims[i], width, 0x1fe, device, &q);
    if (combined(1, xq) || combined(2, xq + 4)) same = false;
    auto check = [&] {
        for (int n = 2; n <= pitch; ++n) {
            std::memset(a, 0xa5, outputs * sizeof(float));
            std::memset(b, 0xa5, outputs * sizeof(float));
            k::native_q8_0_mmvq(w[0], xq, a, width, qrows, n, &q);
            k::native_q8_0_mmvq(w[1], xq, a + koff, width, kvrows, n, &q);
            k::native_q8_0_mmvq(w[2], xq, a + voff, width, kvrows, n, &q);
            k::bf16_gemv_fp32_mmvf_multi(x, width, index, a + ik, 128, width, 128, n, &q);
            k::bf16_gemv_fp32_mmvf_multi(x, width, index + width * 128, a + iq, 512, width, 512, n, &q);
            const bool ok = combined(n, xq) &&
                k::qwen4_indexer_pair(x, index, index + width * 128, b + ik, b + iq, n, &q);
            q.wait_and_throw();
            if (!ok || std::memcmp(a, b, outputs * sizeof(float))) {
                std::fprintf(stderr, "QSA projection mismatch at %d columns\n", n);
                same = false;
            }
        }
    };
    check();
    for (auto* weight : w) k::b60_release_mtp_q8_cache(weight, device, &q);
    for (int i = 0; i < 3; ++i) k::b60_register_dense_q8_candidate(w[i], dims[i], width, device);
    k::b60_build_dense_q8_caches();
    check();
    k::b60_release_dense_q8_caches();
    sycl::free(packed, q);
    sycl::free(x, q);
    sycl::free(xq, q);
    sycl::free(index, q);
    sycl::free(a, q);
    sycl::free(b, q);
    return same;
}

// Verification uses in-order kernels. Only compare the host views once all
// dependent commands have completed, including writes to the snapshot slots.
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

// Both GDN paths read the same initial recurrent state. A weight
// hint must leave the guarded outputs, including every Q8 scale, intact.
static bool check_gdn_output_hint(sycl::queue& q) {
    constexpr int rows = 8, width = 4096, channels = 8192, heads = 32;
    WindowBuffers b{q, {}};
    auto* panel = b.take<uint8_t>(k::qwen4_output::code_bytes);
    q.memset(panel, 0x58, k::qwen4_output::code_bytes);
    std::mt19937 rng(8137);
    auto data = [&](int count) {
        auto* p = b.take(count);
        for (int i = 0; i < count; i++) p[i] = float(int(rng() % 2049) - 1024) * 0x1p-14f;
        return p;
    };
    auto* state = data(width * 128);
    auto* h = data(rows * channels);
    auto* gate = data(rows * heads);
    auto* beta = data(rows * heads);
    auto* z = data(rows * width);
    auto* gamma = data(128);
    auto* parents = b.take<int32_t>(rows);
    for (int i = 0; i < rows; ++i) parents[i] = i == 0 ? -1 : (i - 1) / 2;
    // Verify all rows and the unrequested tail, for both linear and tree histories.
    auto* history = data(channels * 3);
    auto* qkv = data(rows * channels);
    auto* filter = data(channels * 4);
    constexpr size_t elements = rows * channels + 16;
    auto* expected = b.take(elements);
    auto* actual = b.take(elements);
    for (int n = 2; n <= rows; ++n) {
        for (bool tree : {false, true}) {
            q.memset(expected, 0x5a, elements * sizeof(float));
            q.memset(actual, 0x5a, elements * sizeof(float));
            if (tree) {
                k::qwen_tree_gdn::conv(&q, history, qkv, filter, expected, parents, n, 1.e-6f);
                k::qwen_tree_gdn::conv_impl<true, true>(&q, state, history, qkv, filter, actual, parents, n, 1.e-6f);
            } else {
                k::gdn_conv_l2_multi(history, qkv, filter, expected, channels, heads, 1.e-6f, n, &q);
                k::qwen_tree_gdn::conv_impl<false, true>(&q, state, history, qkv, filter, actual, nullptr, n, 1.e-6f);
            }
            q.wait_and_throw();
            if (std::memcmp(expected, actual, elements * sizeof(float))) {
                std::fprintf(stderr, "GDN convolution differs with state prefetch, %d rows, tree=%d\n", n, int(tree));
                return false;
            }
        }
    }
    const size_t bytes = k::native_q8_1_bytes(width, rows) + 64;
    auto* x = b.take<uint8_t>(bytes * 2);
    constexpr size_t count = rows * width + 16;
    auto* y = b.take(count * 2);
    for (int n = 2; n <= rows; ++n)
        for (bool tree : {false, true}) {
            q.memset(x, 0xa5, 2 * bytes);
            q.memset(y, 0x5a, 2 * count * sizeof(float));
            for (int arm = 0; arm < 2; ++arm) {
                auto* dest = y + arm * count;
                auto* im = x + arm * bytes;
                const auto* codes = arm ? panel : nullptr;
                if (tree) {
                    k::qwen_tree_gdn::step_shared(&q, state, h, gate, beta, z, gamma, 1.e-6f, dest, im, parents, n,
                                                  codes);
                } else if (!k::gdn_try_qwen4_readonly_norm(state, h, channels, gate, beta, z, gamma, 1.e-6f, dest, 16,
                                                           heads, n, &q, im, codes))
                    return false;
            }
            q.wait_and_throw();
            if (std::memcmp(x, x + bytes, bytes) || std::memcmp(y, y + count, count * sizeof(float))) {
                std::fprintf(stderr, "GDN output differs with hints, %d rows, tree=%d\n", n, int(tree));
                return false;
            }
        }
    return true;
}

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
    constexpr int dim = 128, blocks = 1030;
    auto* raw = b.take(tokens * dim);
    auto* steps = b.take<int32_t>(tokens * k::kStepCount);
    auto* parents = b.take<int32_t>(tokens);
    auto* prefix = b.take(blocks * dim);
    auto* dead = b.take(dim);
    auto* overlay = b.take(tokens * 2 * dim);
    auto* expected = b.take(tokens * blocks);
    auto* scores = b.take(tokens * blocks);
    fill(raw, tokens * dim);
    fill(prefix, blocks * dim);
    fill(dead, dim);
    for (int n = 2; n <= tokens; ++n) {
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

        // Append each ancestry independently. The last two rows are
        // siblings, so they share a depth but may finish different keys.
        const int root = 4095 - (n - 2) % 4;
        k::QsaScoreRows view{};
        view.n = n;
        WindowBuffers scratch{q, {}};
        for (int t = 0; t < n; ++t) {
            parents[t] = t == n - 1 && t > 1 ? t - 2 : t - 1;
            const int p = t ? steps[parents[t] * k::kStepCount + k::kStepPos] + 1 : root;
            auto* st = steps + t * k::kStepCount;
            st[k::kStepPos] = p;
            st[k::kStepNKv] = p + 1;
            st[k::kStepNBid] = (p + 1) / 4;
            st[k::kStepWidth] = k::qsa_selection_width(p + 1, shape);
        }
        for (int t = 0; t < n; ++t) {
            const int count = steps[t * k::kStepCount + k::kStepPos] + 1 - root;
            auto* path = scratch.take(count * dim);
            auto* seq = scratch.take<int32_t>(count);
            for (int j = count - 1, node = t; j >= 0; --j, node = parents[node]) {
                seq[j] = root + j;
                std::copy_n(raw + dim * node, dim, path + dim * j);
            }
            k::QsaIndexerBuffers state{scratch.take(384), dead, scratch.take(blocks * dim), scratch.take<int32_t>(1)};
            std::copy_n(tail, 384, state.tail);
            std::copy_n(prefix, blocks * dim, state.pooled);
            view.pooled[t] = state.pooled;
            view.dead[t] = dead;
            k::native_qsa_indexer_append_steps(path, seq, 1, count, 0, gamma + 512, eps, state, shape, 4 * blocks, rope, &q);
        }
        k::qsa_block_scores_rows(view, ref, steps, n, blocks, shape, expected, &q);
        q.memcpy(got, input, tokens * index * sizeof(float));
        k::qwen4_stage::prepare(&q, n, rows, rope, eps, k::qwen4_stage::Branch{raw, gamma + 512, steps, parents, overlay});
        k::qwen4_tree_scores(prefix, dead, overlay, got, steps, n, blocks, scores, &q);
        q.wait_and_throw();
        if (std::memcmp(ref, got, floats * sizeof(float)) || std::memcmp(a, c, bytes)) {
            std::fprintf(stderr, "QSA branch preparation mismatch with %d rows\n", n);
            return false;
        }
        for (int t = 0; t < n; ++t) {
            const int end = steps[t * k::kStepCount + k::kStepNBid];
            const auto* blocks_ref = view.pooled[t] + (root / 4) * dim;
            if (std::memcmp(blocks_ref, overlay + 2 * t * dim, (end - root / 4) * dim * sizeof(float)) ||
                std::memcmp(expected + t * blocks, scores + t * blocks, (end + 1) * sizeof(float))) {
                std::fprintf(stderr, "QSA branch keys or scores mismatch at row %d of %d\n", t, n);
                return false;
            }
        }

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
            std::copy_n(input, tokens * index, got);
            std::memset(got + floats - 384, 0x69, 384 * sizeof(float));
            k::QsaIndexerBuffers prior{serial, serial + 3 * dim, serial + 4 * dim, last};
            k::native_qsa_indexer_append_steps(raw, slots, step, n, 0, gamma + 512, eps, prior, shape, cells, rope, &q);
            auto current = rows;
            current.before = linear;
            k::qwen4_stage::Linear state{raw, gamma + 512, linear, linear + 3 * dim, linear + 4 * dim, last + 1, cells};
            k::qwen4_stage::prepare(&q, n, current, rope, eps, state);
            q.wait_and_throw();
            if (std::memcmp(serial, linear, words * sizeof(float)) || last[0] != last[1] ||
                std::memcmp(tail, current.snapshot, 384 * sizeof(float))) {
                std::fprintf(stderr, "QSA linear index mismatch at position %d with %d rows\n", start, n);
                return false;
            }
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
                std::fprintf(stderr, "PLE result or history mismatch with %d rows, tree=%d\n", n, int(tree));
                return false;
            }
        }
    }
    return true;
}

int main() {
    auto& q = dpct::get_in_order_queue();
    if (!strata::qwen4_bmg::verify(q.get_device())) return 77;
    strata::qwen4_bmg::resident_serving.store(true, std::memory_order_relaxed);

    if (!check_qsa_prepare(q) || !check_ple_window(q) || !check_gdn_output_hint(q)) return 1;
    if (!check_qsa_projections(q) || !check_qsa_merge(q)) return 1;
    if (!check_q8_soa(q, 4096, 2048) || !check_q8_soa(q, 2048, 8192) || !check_q8_soa(q, 2048, 512)) return 1;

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
    bool same = check_gated_q8(q, 3, 32, 1);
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
    same = check_shared_route(q, x, quantized, gguf.data(), packed.data(), weights, reordered) && same;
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
    for (float& value : bf16_input) value = float(int(random() % 16777215) - 8388607) * 0x1p-23f;
    std::vector<float> host_ref(columns * bf16_ldy);
    for (int t = 0; t < columns; ++t)
        for (int row = 0; row < 512; ++row)
            host_ref[t * bf16_ldy + row] =
                projection_reference(bf16_input.data() + t * bf16_ldx, bf16_weights.data() + row * width);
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
                if (std::memcmp(expected.data() + at, actual.data() + at, height * sizeof(float)) ||
                    std::memcmp(host_ref.data() + at, actual.data() + at, height * sizeof(float))) {
                    std::fprintf(stderr, "BF16 projection mismatch at %d outputs and %d tokens\n", height, n);
                    same = false;
                    break;
                }
            }
        }
    }
    sycl::free(bf16_x, q);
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
    // Include both sides of the softplus cutoff and sentinel rows.
    constexpr int heads = 32, plane = heads * columns;
    auto* params = sycl::malloc_shared<float>(2 * heads, q);
    auto* ref_ab = sycl::malloc_shared<float>(2 * plane, q);
    auto* got_ab = sycl::malloc_shared<float>(2 * plane, q);
    for (int i = 0; i < heads; ++i) {
        params[i] = (i % 3 == 0 ? 24.f : (i - 16) * .25f);
        params[i + heads] = -(i + 1) * .0625f;
    }
    k::Qwen4GdnAB ab{x, bf16_w, bf16_w + width * heads, params, params + heads, got_ab, got_ab + plane};
    for (int n = 2; n <= columns; ++n) {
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
