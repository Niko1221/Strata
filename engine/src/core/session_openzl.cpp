#include "session_openzl.hpp"
#include <openzl/openzl.h>
#include <openzl/zl_compressor_serialization.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>

namespace strata::core::session_openzl {
namespace {
#include "session_openzl_graphs.inc"
struct Profile {
    std::span<const uint8_t> bytes;
    size_t width;
};
constexpr Profile profiles[] = {{{}, 1}, {INT8_K, 256}, {FP16_K_scale, 2},
                                {GDN_recurrence, 4}, {PLE, 4}, {Token_IDs, 4}};
struct Encoder {
    std::array<ZL_Compressor*, std::size(profiles)> graphs{};
    ZL_CCtx* ctx = ZL_CCtx_create();
    ~Encoder() {
        ZL_CCtx_free(ctx);
        for (auto* g : graphs) ZL_Compressor_free(g);
    }
    size_t compress(Field field, std::span<const uint8_t> input, std::span<uint8_t> dst) {
        const size_t index = static_cast<size_t>(field);
        auto*& graph = graphs[index];
        if (!ctx) return 0;
        if (!graph) {
            auto* loader = ZL_CompressorDeserializer_create();
            auto* g = ZL_Compressor_create();
            const auto blob = profiles[index].bytes;
            const bool loaded = loader && g && !ZL_isError(ZL_CompressorDeserializer_deserialize(
                    loader, g, blob.data(), blob.size(), nullptr, 0));
            ZL_CompressorDeserializer_free(loader);
            if (!loaded) { ZL_Compressor_free(g); return 0; }
            graph = g;
        }
        if (ZL_isError(ZL_CCtx_refCompressor(ctx, graph))) return 0;
        auto r = ZL_CCtx_compress(ctx, dst.data(), dst.size(), input.data(), input.size());
        return ZL_isError(r) ? 0 : ZL_validResult(r);
    }
};
}

size_t encode(std::span<const uint8_t> plain, const std::vector<Range>& ranges, std::span<uint8_t> out) {
    thread_local Encoder encoder;
    size_t used = 0;
    auto append = [&](Field field, size_t bytes) {
        if (!bytes) return true;
        if (out.size() - used <= 8 || bytes > plain.size()) return false;
        auto dst = out.subspan(used + 8);
        size_t stored = 0;
        if (field != Field::raw && bytes >= 64)
            stored = encoder.compress(field, plain.first(bytes), dst);
        if (!stored || stored >= bytes) {
            if (bytes > dst.size()) return false;
            std::memcpy(dst.data(), plain.data(), bytes);
            stored = bytes;
        }
        const uint32_t header[] = {static_cast<uint32_t>(bytes), static_cast<uint32_t>(stored)};
        std::memcpy(out.data() + used, header, sizeof(header));
        used += sizeof(header) + stored;
        plain = plain.subspan(bytes);
        return true;
    };
    for (const auto& r : ranges) {
        size_t width = profiles[static_cast<size_t>(r.field)].width;
        size_t prefix = std::min(r.bytes, (width - r.field_offset % width) % width);
        size_t tail = (r.bytes - prefix) % width;
        if (!append(Field::raw, prefix) || !append(r.field, r.bytes - prefix - tail) ||
            !append(Field::raw, tail)) return 0;
    }
    return plain.empty() ? used : 0;
}

bool decode(std::span<const uint8_t> packed, std::span<uint8_t> plain) {
    thread_local std::unique_ptr<ZL_DCtx, decltype(&ZL_DCtx_free)> ctx(ZL_DCtx_create(), ZL_DCtx_free);
    while (!packed.empty()) {
        uint32_t h[2];
        if (packed.size() < sizeof(h)) return false;
        std::memcpy(h, packed.data(), sizeof(h));
        packed = packed.subspan(sizeof(h));
        const auto [logical, stored] = h;
        if (!stored || stored > logical || stored > packed.size() || logical > plain.size()) return false;
        if (logical == stored) {
            std::memcpy(plain.data(), packed.data(), stored);
        } else {
            if (!ctx) return false;
            auto size = ZL_getDecompressedSize(packed.data(), stored);
            if (ZL_isError(size) || ZL_validResult(size) != logical) return false;
            auto r = ZL_DCtx_decompress(ctx.get(), plain.data(), logical, packed.data(), stored);
            if (ZL_isError(r) || ZL_validResult(r) != logical) return false;
        }
        packed = packed.subspan(stored);
        plain = plain.subspan(logical);
    }
    return plain.empty();
}
}
