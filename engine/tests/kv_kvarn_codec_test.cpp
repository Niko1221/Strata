#include "strata/kernels/kv_kvarn.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace strata::kernels;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::exit(1); \
} } while (false)

static void layouts() {
    CHECK(kv_ext_abi_version == 3);
    constexpr uint32_t bits[] = {2, 3, 4, 5, 6, 7, 8};
    constexpr uint32_t payload128[] = {4096, 6144, 8192, 10240, 12288, 14336, 16384};
    constexpr uint32_t payload64[] = {2048, 3072, 4096, 5120, 6144, 7168, 8192};
    constexpr uint32_t formats[] = {6, 7, 5, 8, 9, 10, 11};
    for (int i = 0; i < 7; ++i) {
        const auto fmt = kv_ext_kvarn_format_for_bits(bits[i]);
        CHECK(static_cast<uint32_t>(fmt) == formats[i]);
        CHECK(kv_ext_is_kvarn(formats[i]) && kv_ext_kvarn_bits(formats[i]) == bits[i]);
        const auto bytes = kv_ext_kvarn_record_bytes(bits[i]);
        CHECK(bytes == payload128[i] + 768 && (bytes % 256) == 0);
        KvExtLayout ext{};
        CHECK(kv_ext_layout(1024, 128, 128, 128, 2, 256, ext, bits[i]));
        CHECK(ext.k_plane_bytes == 7 * 4 * bytes && ext.v_plane_bytes == ext.k_plane_bytes);
        KvExtPolicy raw{}, resolved{};
        raw.format = fmt;
        raw.max_context = 1024;
        raw.cuda_sm = 86;
        CHECK(kv_ext_validate_policy(raw, resolved) == KvExtPolicyError::None);
        CHECK(resolved.tail_tokens == 128 && resolved.iterations == 16);
        for (const auto rows : {64u, 128u}) {
            for (const auto cols : {64u, 128u}) {
                if (rows == 64 && cols == 64) continue;
                const auto layout = kvarn_record_layout(rows, cols, bits[i]);
                const auto payload = rows == cols ? payload128[i] : payload64[i];
                CHECK(layout.scale_offset == payload);
                CHECK(layout.zp_offset == payload + 2 * rows);
                CHECK(layout.other_offset == payload + 4 * rows);
                CHECK(layout.bytes == payload + 4 * rows + 2 * cols);
            }
        }
    }
    CHECK(kvarn_record_layout(1, 3, 3).scale_offset == 2);
    CHECK(kvarn_record_layout(128, 128, 7).bytes == 15104);
    CHECK(kvarn_record_layout(UINT32_MAX, UINT32_MAX, 8).bytes == 0);
}

static void compile_matrix() {
#if !defined(STRATA_KVARN_ALL_PAIRS) && !defined(STRATA_KVARN_K_GE_V)
    constexpr uint32_t default_mixed[][2] = {
        {8, 7}, {8, 6}, {8, 5}, {7, 6}, {7, 5}, {6, 5}, {6, 4}, {5, 4}, {4, 3}, {3, 2},
    };
#endif
    int count = 0;
    for (uint32_t k = 2; k <= 8; ++k) {
        for (uint32_t v = 2; v <= 8; ++v) {
#if defined(STRATA_KVARN_ALL_PAIRS)
            const bool enabled = true;
#elif defined(STRATA_KVARN_K_GE_V)
            const bool enabled = k >= v;
#else
            bool enabled = k == v;
            for (const auto& pair : default_mixed) enabled |= k == pair[0] && v == pair[1];
#endif
            CHECK(kv_ext_kvarn_pair_compiled(k, v) == enabled);
            count += enabled;
            const auto format = static_cast<uint32_t>(kv_ext_kvarn_format_for_pair(k, v));
            CHECK(kv_ext_kvarn_k_bits(format) == k && kv_ext_kvarn_v_bits(format) == v);
            CHECK(kv_ext_kvarn_mixed(format) == (k != v));
            KvExtPolicy raw{}, resolved{};
            raw.format = static_cast<KvExtFormat>(format);
            raw.max_context = 1024;
            raw.cuda_sm = 86;
            CHECK(kv_ext_validate_policy(raw, resolved) == KvExtPolicyError::None);
            CHECK(resolved.format == raw.format && resolved.tail_tokens == 128 && resolved.iterations == 16);
            KvExtLayout layout{};
            CHECK(kv_ext_layout(1024, 128, 128, 128, 2, 256, layout, k, v));
            CHECK(layout.k_plane_bytes == 28 * kv_ext_kvarn_record_bytes(k));
            CHECK(layout.v_plane_bytes == 28 * kv_ext_kvarn_record_bytes(v));
        }
    }
    CHECK(!kv_ext_kvarn_pair_compiled(1, 4) && !kv_ext_kvarn_pair_compiled(8, 9));
    std::printf("KVarN compile matrix: %d ordered pairs\n", count);
}

static void schedule() {
    CHECK(kv_ext_sealed_until(255, 0, 128) == 128);
    CHECK(kv_ext_sealed_until(256, 0, 128) == 256);
    CHECK(kv_ext_sealed_until(383, 128, 128) == 128);
    CHECK(kv_ext_sealed_until(384, 128, 128) == 256);
    CHECK(kv_ext_sealed_until(UINT32_MAX, UINT32_MAX, 128) == 0);
    CHECK(kv_ext_retained_lower_bound(385, 128, 128, 128) == 128);
    CHECK(kv_ext_retained_lower_bound(385, 128, 128, 0) == 129);
    CHECK(kv_ext_retained_lower_bound(3, 0, 128, 0) == 3);
    CHECK(kv_ext_ring_capacity(128, 128, 128) == 512);
    CHECK(kv_ext_ring_capacity(0, 128, 0) == 0);
    CHECK(kv_ext_ring_capacity(UINT32_MAX, UINT32_MAX, 128) == (uint64_t{1} << 34));

    KvExtLayout layout{};
    CHECK(kv_ext_layout(32768, 128, 128, 128, 2, 256, layout));
    CHECK(layout.groups == 255 && layout.k_group_bytes == 35840 && layout.v_group_bytes == layout.k_group_bytes);
    CHECK(layout.k_plane_bytes == 9139200);
    CHECK(layout.exact_row_bytes == 2048 && layout.ring_bytes == 1048576);
    CHECK(kv_ext_layout(127, 0, 128, 128, 2, 256, layout));
    CHECK(layout.groups == 0 && layout.k_plane_bytes == 0 && layout.v_plane_bytes == 0);
    CHECK(layout.ring_capacity == 128);
    for (uint32_t group : {0u, 128u}) {
        CHECK(kv_ext_layout(32768, 32768, 128, group, 2, 256, layout));
        CHECK(layout.groups == 0 && layout.ring_capacity == 32768 && layout.ring_bytes == 67108864);
        CHECK(kv_ext_layout(32769, 32768, 128, group, 2, 256, layout));
        CHECK(layout.ring_capacity == 65536);
    }
    CHECK(kv_ext_layout(128, 0, 128, 0, 2, 256, layout) && layout.ring_capacity == 0);
    CHECK(!kv_ext_layout(INT32_MAX, 128, 128, 128, UINT32_MAX, UINT32_MAX - 127, layout));

    KvExtPolicy policy{};
    policy.format = KvExtFormat::Kvarn4;
    policy.max_context = 32768;
    policy.cuda_sm = 86;
    KvExtPolicy resolved{};
    CHECK(kv_ext_validate_policy(policy, resolved) == KvExtPolicyError::None);
    CHECK(resolved.tail_tokens == 128);
    CHECK(resolved.rewind_horizon == 128 && resolved.iterations == 16);
    policy.has_tail = true;
    CHECK(kv_ext_validate_policy(policy, resolved) == KvExtPolicyError::None);
    CHECK(resolved.tail_tokens == 0);
    policy.tail_tokens = 1;
    CHECK(kv_ext_validate_policy(policy, resolved) != KvExtPolicyError::None);
    policy.tail_tokens = 128;
    for (auto format : {KvExtFormat::Fp16, KvExtFormat::SealKv}) {
        policy.format = format;
        CHECK(kv_ext_validate_policy(policy, resolved) != KvExtPolicyError::None);
    }
    policy.format = KvExtFormat::Int8;
    policy.streaming = true;
    CHECK(kv_ext_validate_policy(policy, resolved) != KvExtPolicyError::None);
    policy.streaming = false;
    policy.cuda_sm = 70;
    CHECK(kv_ext_validate_policy(policy, resolved) != KvExtPolicyError::None);
}

static void classify() {
    KvExtDesc desc{};
    desc.max_context = 8192;
    desc.ring_mask = 511;
    const KvExtFormat formats[] = {KvExtFormat::Kvarn2, KvExtFormat::Kvarn3, KvExtFormat::Kvarn4,
        KvExtFormat::Kvarn5, KvExtFormat::Kvarn6, KvExtFormat::Kvarn7, KvExtFormat::Kvarn8,
        KvExtFormat::Q4_0, KvExtFormat::Int8, KvExtFormat::Fp8, KvExtFormat::K8V4};
    for (size_t i = 0; i < std::size(formats); ++i) {
        const auto format = formats[i];
        const bool kvarn = i < 7;
        desc.format = static_cast<uint32_t>(format);
        for (auto tail : {0u, 128u, 512u, 1024u, 2048u}) {
            desc.tail_tokens = tail;
            for (auto q : {0u, 1u, 3u, 4u, 15u, 16u, 127u, 128u, 129u, 255u, 256u,
                           257u, 383u, 384u, 385u, 5504u}) {
                const uint32_t pos0 = q > 16 ? q - 16 : 0;
                const uint32_t valid = pos0 > 255 ? pos0 - 255 : 0;
                const int boundary = kvarn ? 128 *
                    std::max(0, (int(q) - int(tail)) / 128)
                    : std::max(0, int(q) + 1 - int(tail));
                for (uint32_t p = 0; p <= q + 1; ++p) {
                    KvExtSource expected{KvExtSourceKind::ErrorMissing, 0};
                    if (p <= q) {
                        if (int(p) >= boundary) {
                            if (p >= pos0) expected = {KvExtSourceKind::Current, p - pos0};
                            else if (p >= valid) expected = {KvExtSourceKind::Ring, p % 512};
                        } else if (kvarn) expected = {KvExtSourceKind::Sealed, p / 128};
                        else expected = {KvExtSourceKind::LegacyBody, p};
                    }
                    const auto result = kv_ext_classify(desc, q, p, pos0, 17, valid, q + 1);
                    CHECK(result.kind == expected.kind && result.index == expected.index);
                }
            }
        }
    }
    desc.format = static_cast<uint32_t>(KvExtFormat::Kvarn4);
    desc.tail_tokens = 128;
    CHECK(kv_ext_classify(desc, 384, 128, 384, 1, 128, 128).kind == KvExtSourceKind::ErrorMissing);
    CHECK(kv_ext_classify(desc, 384, 384, 384, 0, 128, 256).kind == KvExtSourceKind::ErrorMissing);
}

static void codec() {
    std::array<uint16_t, 128 * 128> tile{};
    std::array<float, 128 * 128> decoded{};
    Kvarn4Record record{}, precise{};
    CHECK(kvarn4_encode_tile_cpu_fp32(tile.data(), 16, record));
    CHECK(kvarn4_encode_tile_cpu_fp64(tile.data(), 16, precise));
    // All scores tie at zero. Each pass keeps the later state (exp(-0.3) in other).
    for (uint16_t other : record.other) CHECK(other == 0x39ed);
    CHECK(std::memcmp(&record, &precise, sizeof(record)) == 0);
    for (uint8_t byte : record.codes) CHECK(byte == 0);
    for (uint16_t scale : record.scale) CHECK(scale == 0);
    for (uint16_t zp : record.zp) CHECK(zp == 0);

    // The unscaled state gives a fixed min/max, interior ties, and a literal byte fixture.
    for (int r = 0; r < 128; ++r) {
        for (int c = 0; c < 128; ++c) {
            const int column = c % 8;
            const float value = column == 7 ? 15.0f : (column == 0 ? 0.0f : column - 0.5f);
            tile[r * 128 + c] = f16_from_f32(value + float(r % 4));
        }
    }
    CHECK(kvarn4_encode_tile_cpu_fp32(tile.data(), 0, record));
    constexpr uint8_t bytes[] = {0x10, 0x32, 0x54, 0xf6};
    for (size_t i = 0; i < sizeof(record.codes); ++i) CHECK(record.codes[i] == bytes[i % 4]);
    for (int r = 0; r < 128; ++r) {
        CHECK(record.scale[r] == 0x3c00);
        CHECK(record.zp[r] == f16_from_f32(float(r % 4)));
        CHECK(record.other[r] == 0x3c00);
    }
    kvarn4_decode_tile_cpu(record, decoded.data());
    for (int r = 0; r < 128; ++r) {
        for (int c = 0; c < 128; ++c) {
            CHECK(decoded[r * 128 + c] == float((c % 8 == 7 ? 15 : c % 8) + r % 4));
        }
    }

    uint32_t rng = 42;
    for (int fixture = 0; fixture < 6; ++fixture) {
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 128; ++c) {
                rng = rng * 1664525u + 1013904223u;
                const float values[] = {r == c ? 1.0f : 0.0f, (r - c) / 128.0f,
                    (r + c) % 2 ? -1.0f : 1.0f, (int(rng >> 24) - 128) / 128.0f,
                    r == 0 && c == 0 ? 16.0f : 1.0f, (int(rng >> 24) - 128) * 0x1p-24f};
                tile[r * 128 + c] = f16_from_f32(values[fixture]);
            }
        }
        for (auto iterations : {8u, 16u}) {
            CHECK(kvarn4_encode_tile_cpu_fp32(tile.data(), iterations, record));
            CHECK(kvarn4_encode_tile_cpu_fp64(tile.data(), iterations, precise));
            kvarn4_decode_tile_cpu(precise, decoded.data());
            for (float x : decoded) CHECK(std::isfinite(x));
        }
    }
    tile.fill(0x7bff);
    CHECK(kvarn4_encode_tile_cpu_fp32(tile.data(), 0, record));
    CHECK(record.zp[0] == 0x7bff);
    for (auto invalid : {0x7c00, 0xfc00, 0x7e00}) {
        tile[113] = static_cast<uint16_t>(invalid);
        CHECK(!kvarn4_encode_tile_cpu_fp32(tile.data(), 16, record));
        CHECK(!kvarn4_encode_tile_cpu_fp64(tile.data(), 16, precise));
    }
}

static void width_codec() {
    std::array<uint16_t, 128 * 128> tile{};
    std::array<float, 128 * 128> decoded{};
    std::array<uint8_t, 17152> fp32{}, fp64{};
    for (uint32_t bits = 2; bits <= 8; ++bits) {
        const uint32_t mask = (1u << bits) - 1;
        for (uint32_t r = 0; r < 128; ++r) {
            for (uint32_t c = 0; c < 128; ++c) {
                const auto code = c == 0 ? 0 : c == 127 ? mask : (23 * c + r) & mask;
                tile[r * 128 + c] = f16_from_f32(float(code + r));
            }
        }
        CHECK(kvarn_encode_tile_cpu_fp32(tile.data(), 0, bits, fp32.data()));
        CHECK(kvarn_encode_tile_cpu_fp64(tile.data(), 0, bits, fp64.data()));
        CHECK(std::memcmp(fp32.data(), fp64.data(), kv_ext_kvarn_record_bytes(bits)) == 0);
        CHECK(kvarn_decode_tile_cpu(fp32.data(), bits, decoded.data()));
        for (uint32_t i = 0; i < tile.size(); ++i) {
            const auto code = uint32_t(f32_from_f16(tile[i])) - i / 128;
            for (uint32_t b = 0; b < bits; ++b) {
                const uint32_t bit = i * bits + b;
                CHECK(((fp32[bit / 8] >> (bit % 8)) & 1) == ((code >> b) & 1));
            }
            CHECK(decoded[i] == f32_from_f16(tile[i]));
        }
        CHECK(kvarn_encode_tile_cpu_fp32(tile.data(), 0, bits, fp32.data(), true));
        CHECK(kvarn_encode_tile_cpu_fp64(tile.data(), 0, bits, fp64.data(), true));
        CHECK(std::memcmp(fp32.data(), fp64.data(), kv_ext_kvarn_record_bytes(bits)) == 0);
        CHECK(kvarn_decode_tile_cpu(fp32.data(), bits, decoded.data(), true));
        for (uint32_t r = 0; r < 128; ++r) {
            for (uint32_t c = 0; c < 128; ++c) {
                const auto i = r * 128 + c;
                const auto code = uint32_t(f32_from_f16(tile[i])) - r;
                for (uint32_t b = 0; b < bits; ++b) {
                    const uint32_t bit = (c * 128 + r) * bits + b;
                    CHECK(((fp32[bit / 8] >> (bit % 8)) & 1) == ((code >> b) & 1));
                }
                CHECK(decoded[i] == f32_from_f16(tile[i]));
            }
        }
        for (uint16_t invalid : {uint16_t{0x7c00}, uint16_t{0xfc00}, uint16_t{0x7e00}}) {
            tile[127] = invalid;
            CHECK(!kvarn_encode_tile_cpu_fp32(tile.data(), 16, bits, fp32.data()));
            CHECK(!kvarn_encode_tile_cpu_fp64(tile.data(), 16, bits, fp64.data()));
        }
    }
}

static void transform() {
    float input[256]{}, output[256]{}, recovered[256]{};
    for (int i = 0; i < 256; ++i) {
        input[i] = 16;
        fwht256_cpu_ref(input, output);
        for (int j = 0; j < 256; ++j) {
            unsigned bits = i & j;
            int parity = 0;
            for (; bits; bits >>= 1) parity ^= bits & 1;
            CHECK(output[j] == (parity ? -1.0f : 1.0f));
        }
        fwht256_cpu_ref(output, recovered);
        CHECK(std::memcmp(input, recovered, sizeof(input)) == 0);
        input[i] = 0;
    }
}

int main() {
    layouts();
    compile_matrix();
    schedule();
    classify();
    codec();
    width_codec();
    transform();
    std::puts("KVarN2-8 CPU codec and layout checks passed");
}
