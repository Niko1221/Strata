#include "strata/core/kv_ext_snapshot.hpp"
#include "strata/kernels/kv_bench.hpp"

#include "strata/core/conversation_file.hpp"
#include "strata/core/kv_ext_runtime.hpp"

#if defined(STRATA_HAS_KV_EXT)
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_memory.hpp"
#include "conversation_checked.hpp"
#include "conversation_kv_layout.hpp"
#endif

#include <algorithm>
#include <cstring>

namespace strata::core {
using namespace kernels;

bool session_extended_kv_sizes(const ExtendedKvMetadata& m, uint64_t expected_end,
                               std::array<uint64_t, 4>& sizes) {
    using namespace strata::kernels;
    const auto* format = kv_ext_wire_traits(m.format);
    if (!format) return false;
    const bool records = format->is_kvarn;
    if (m.version != kExtendedKvMetadataVersion ||
        m.record_version != (records ? kv_ext_kvarn_record_version : 0u) ||
        m.end != expected_end || m.end > INT32_MAX || m.tail % 128 ||
        m.group != format->group_tokens || m.rewind != (records || m.tail ? 128u : 0u) ||
        m.valid_from > m.end || m.sealed != kv_ext_sealed_until(m.end, m.tail, m.group) ||
        (records ? m.iterations != 8 && m.iterations != 16 : m.iterations != 0 || !m.tail))
        return false;
    const uint32_t lower = kv_ext_retained_lower_bound(m.end, m.tail, m.rewind, m.group);
    const uint32_t live = kv_ext_retained_lower_bound(m.end, m.tail, 0, m.group);
    if (m.valid_from < lower || m.valid_from > live ||
        m.end - m.valid_from > kv_ext_ring_capacity(m.tail, m.rewind, m.group)) return false;
    const uint64_t body_rows = (uint64_t{m.end} + 3) & ~uint64_t{3};
    const uint32_t basis = (format->rot_k ? KvExtRotateK : 0) | (format->rot_v ? KvExtRotateV : 0);
    if (m.basis != basis && !(format->optional_rotation && m.basis == (KvExtRotateK | KvExtRotateV)))
        return false;
    uint64_t k_body = body_rows * format->k_body_row_bytes;
    uint64_t v_body = body_rows * format->v_body_row_bytes;
    if (records) {
        const uint64_t tiles = uint64_t{m.sealed} / format->group_tokens * kKvExtRecordsPerGroup;
        k_body = tiles * kv_ext_kvarn_record_bytes(format->k_bits);
        v_body = tiles * kv_ext_kvarn_record_bytes(format->v_bits);
    } else if (!format->k_body_row_bytes || !format->v_body_row_bytes) {
        return false;
    }
    if (m.k_body != k_body || m.v_body != v_body) return false;
    const uint64_t ring_bytes = uint64_t{m.end - m.valid_from} * 1024;
    sizes = {k_body, v_body, ring_bytes, ring_bytes};
    return true;
}

bool ExtendedKvView::bind(const ConversationKv& layer, uint64_t expected_end) {
    return (!layer.landing || layer.landing->load() != ConversationKv::Landing::failed) &&
           layer.format == kExtendedConversationKv &&
           layer.k_scale.read(&metadata, 0, sizeof(metadata)) &&
           session_extended_kv_sizes(metadata, expected_end, sizes) &&
           layer.k.size() == sizes[0] && layer.v.size() == sizes[1] &&
           layer.k_scale.size() == sizeof(metadata) + sizes[2] &&
           layer.v_scale.size() == sizes[3];
}

std::pair<const ConversationBuffer*, size_t> ExtendedKvView::part(const ConversationKv& l, size_t i) const {
    switch (i) {
        case 0: return {&l.k, 0};
        case 1: return {&l.v, 0};
        case 2: return {&l.k_scale, sizeof(metadata)};
        case 3: return {&l.v_scale, 0};
        default: return {&l.pooled, 0};
    }
}

void ExtendedKvView::allocate(ConversationKv& l, const ExtendedKvMetadata& m,
                              const std::array<uint64_t, 4>& sizes, size_t pooled) {
    l.k.resize_for_overwrite(sizes[0]);
    l.v.resize_for_overwrite(sizes[1]);
    l.k_scale.resize_for_overwrite(sizeof(m) + sizes[2]);
    l.v_scale.resize_for_overwrite(sizes[3]);
    l.pooled.resize_for_overwrite(pooled);
    l.k_scale.visit(0, sizeof(m), [&](uint8_t* bytes, size_t n, size_t at) {
        std::memcpy(bytes, reinterpret_cast<const uint8_t*>(&m) + at, n);
        return true;
    });
}


std::pair<ConversationBuffer*, size_t> ExtendedKvView::part(ConversationKv& l, size_t i) const {
    const auto [buffer, offset] = part(std::as_const(l), i);
    return {const_cast<ConversationBuffer*>(buffer), offset};
}

bool write_kv_ext(const ConversationKv& layer, uint64_t end, const KvExtWriteHeader& header,
                  const std::function<void(const ConversationBuffer&, size_t, size_t, bool)>& part) {
    if (layer.landing && layer.landing->load() != ConversationKv::Landing::ready) return false;
    ExtendedKvView view;
    if (!view.bind(layer, end)) return false;
    header(view.metadata);
    for (size_t i = 0; i < view.sizes.size(); ++i) {
        const auto [buffer, offset] = view.part(layer, i);
        part(*buffer, offset, view.sizes[i], false);
    }
    part(layer.pooled, 0, layer.pooled.size(), true);
    return true;
}

bool write_kv_ext(const SessionKvSource& layer, uint64_t end, const KvExtWriteHeader& header,
                  const std::function<void(size_t, bool)>& part) {
    std::array<uint64_t, 4> sizes{};
    if (!layer.extended || layer.format != kExtendedConversationKv ||
        !session_extended_kv_sizes(*layer.extended, end, sizes) ||
        !std::equal(sizes.begin(), sizes.end(), layer.sizes.begin())) return false;
    header(*layer.extended);
    for (size_t i = 0; i < layer.sizes.size(); ++i) part(i, i == sizes.size());
    return true;
}

static bool finite_exact_rows(const ConversationKv& image, const ExtendedKvView& view) {
    // ConversationBuffer can split a row across segments. Read the half bits
    // into aligned storage and skip the metadata preceding the K plane.
    uint16_t chunk[4096];
    for (size_t part = 2; part < 4; ++part) {
        const auto [buffer, base] = view.part(image, part);
        for (size_t pos = 0; pos < view.sizes[part]; pos += sizeof(chunk)) {
            const size_t n = std::min<size_t>(sizeof(chunk), view.sizes[part] - pos);
            if (!buffer->read(chunk, base + pos, n)) return false;
            for (size_t i = 0; i < n / sizeof(uint16_t); ++i)
                if ((chunk[i] & 0x7c00) == 0x7c00) return false;
        }
    }
    return true;
}

bool read_kv_ext(ConversationKv& k, uint64_t end, uint32_t version, const SessionReadLimits& limits,
                 size_t layer_number, const uint64_t& remaining, const std::function<bool(void*, size_t)>& raw,
                 const std::function<bool(uint64_t&, uint64_t)>& count, const std::function<bool(const char*)>& fail) {
    ExtendedKvMetadata meta{};
    std::array<uint64_t, 4> sizes{};
    if (version != kExtendedSessionVersion || k.heads != 2 || k.head_dim != 256 || k.page_size != 4 ||
        k.cells != ((int64_t(end) + 3) & ~int64_t{3}) ||
        k.pooled_rows != (end == 0 ? 0 : (int64_t) end / 4 + 1) ||
        k.idx_dim != 128 || !raw(&meta, sizeof(meta)) ||
        !session_extended_kv_sizes(meta, end, sizes))
        return fail("invalid extended K/V header");
    if (limits.extended_policy) {
        const auto& want = *limits.extended_policy;
        if (layer_number >= limits.max_kv_extension_bytes.size() ||
            !limits.max_kv_extension_bytes[layer_number] ||
            meta.format != want.format || meta.basis != want.basis || meta.iterations != want.iterations ||
            meta.tail != want.tail || meta.rewind != want.rewind)
            return fail("extended K/V policy differs");
    }
    uint64_t total = 0;
    for (uint64_t n : sizes) total += n;
    if (layer_number < limits.max_kv_extension_bytes.size() &&
        sizeof(meta) + total > limits.max_kv_extension_bytes[layer_number])
        return fail("extended K/V exceeds the layer allocation cap");
    if (total > remaining || remaining - total < 8 || total > SIZE_MAX)
        return fail("extended K/V lengths exceed the payload");
    ExtendedKvView::allocate(k, meta, sizes, 0);
    ExtendedKvView view{meta, sizes};
    for (size_t i = 0; i < sizes.size(); ++i) {
        const auto [b, offset] = view.part(k, i);
        if (!b->visit(offset, sizes[i], [&](uint8_t* p, size_t n, size_t) {
                return raw(p, n);
            })) return false;
    }
    if (!finite_exact_rows(k, view)) return fail("nonfinite extended K/V exact row");
    uint64_t pooled = 0;
    const uint64_t expected = uint64_t(k.pooled_rows) * 128 * sizeof(float);
    if (!count(pooled, expected) || pooled != expected ||
        (layer_number < limits.max_kv_bytes.size() && pooled > limits.max_kv_bytes[layer_number][4]))
        return fail("invalid extended K/V pooled indexer length");
    k.pooled.resize_for_overwrite((size_t) pooled);
    if (!k.pooled.visit(0, k.pooled.size(), [&](uint8_t* p, size_t n, size_t) { return raw(p, n); }))
        return false;
    const auto& format = *kv_ext_wire_traits(meta.format);
    if (format.is_kvarn) {
        // The last 768 bytes of each record contain only binary16 metadata.
        auto finite_records = [](const ConversationBuffer& body, uint32_t bits) {
            const size_t record_bytes = kv_ext_kvarn_record_bytes(bits);
            uint16_t fields[384];
            for (size_t offset = record_bytes - sizeof(fields); offset < body.size(); offset += record_bytes) {
                if (!body.read(fields, offset, sizeof(fields))) return false;
                for (uint16_t field : fields) if ((field & 0x7c00) == 0x7c00) return false;
            }
            return true;
        };
        if (!finite_records(k.k, format.k_bits) || !finite_records(k.v, format.v_bits))
            return fail("nonfinite KVarN record metadata");
    }
    return true;
}

bool kv_ext_layer_expected(const SessionReadLimits& limits, size_t layer) {
    return limits.extended_policy && layer < limits.max_kv_extension_bytes.size() &&
           limits.max_kv_extension_bytes[layer] != 0;
}

void set_kv_ext_snapshot_config(SessionConfig& config, const KvExtPolicy& policy) {
    const auto* format = kv_ext_traits(policy.format);
    if (!format || (!format->is_kvarn && !policy.tail_tokens)) return;
    config.extended_kv = policy;
    const bool rotate = format->optional_rotation && config.kv_rot;
    config.kv_basis = (format->rot_k || rotate ? KvExtRotateK : 0) |
                      (format->rot_v || rotate ? KvExtRotateV : 0);
}

void add_kv_ext_fingerprint(SessionIdentityBuilder& b, const SessionConfig& c) {
    if (c.extended_kv) {
        const auto& p = *c.extended_kv;
        const auto* format = kv_ext_traits(p.format);
        const auto bits = format ? format->k_bits : 0;
        b.u64("kv.extension", bits ? strata::kernels::kv_ext_kvarn_record_version : 1u);
        b.u64("kv.format", format ? format->wire_id : UINT64_MAX);
        b.u64("kv.basis", c.kv_basis);
        b.u64("kv.tail", p.tail_tokens);
        b.u64("kv.rewind", p.rewind_horizon);
        b.u64("kv.group", format ? format->group_tokens : 0);
        b.u64("kv.slice", bits ? strata::kernels::kKvExtKvarnWidth : 0);
        b.u64("kv.bits", bits);
        b.u64("kv.iterations", p.iterations);
        b.u64("kv.record_bytes", strata::kernels::kv_ext_kvarn_record_bytes(bits));
        b.u64("kv.rotation_abi", 1);
        if (format && format->v_bits != bits) {
            b.u64("kv.v_bits", format->v_bits);
            b.u64("kv.v_record_bytes", kv_ext_kvarn_record_bytes(format->v_bits));
        }
        // Older K8V4 tail sessions stored a hybrid draft instead of INT8.
        // Bind the corrected draft only when MTP is present (-1 means absent).
        if (format && format->format == KvExtFormat::K8V4 && c.mtp_window >= 0)
            b.u64("kv.draft", kv_ext_traits(format->draft_format)->wire_id);
    }
}

namespace {
bool extended_prefix(const ExtendedKvMetadata& m, uint32_t end, uint32_t& valid_from) {
    if (end > m.end) return false;
    if ((end == 0 || m.valid_from > end) &&
        end == kv_ext_retained_lower_bound(end, m.tail, 0, m.group)) {
        valid_from = end;
        return true;
    }
    valid_from = std::max(m.valid_from, kv_ext_retained_lower_bound(end, m.tail, m.rewind, m.group));
    return valid_from <= kv_ext_retained_lower_bound(end, m.tail, 0, m.group);
}

bool extended_error(std::string& error, const char* message) {
    error = std::string("conversation snapshot: extended KV ") + message;
    return false;
}
} // namespace

bool conversation_kv_can_restore_prefix(const ConversationKv& image, uint32_t upto) {
    if (image.format != kExtendedConversationKv) return true;
    ExtendedKvView view;
    uint32_t from = 0;
    return image.k_scale.read(&view.metadata, 0, sizeof(view.metadata)) &&
           view.bind(image, view.metadata.end) && extended_prefix(view.metadata, upto, from);
}

bool KvRewindBounds::available(uint32_t upto) const {
    uint32_t from = 0;
    for (const auto& m : layers_) if (!extended_prefix(m, upto, from)) return false;
    return true;
}

bool kv_ext_snapshot_hash(const QsaState& st, const ModelGeometry& g, int64_t upto,
                          std::array<uint8_t, 65536>& scratch, uint64_t& hash, std::string& error) {
    // Hash committed planes in wire order. The snapshot source orders wrapped
    // exact rows and zeroes unused legacy cells. The index has its own hash.
    SessionKvSource source;
    if (!kv_ext_snapshot_source(source, st, g, upto, true, error)) return false;
    SessionHasher h(hash);
    h.update(&*source.extended, sizeof(*source.extended));
    for (size_t part = 0; part < 4; ++part) {
        for (size_t pos = 0; pos < source.sizes[part];) {
            const size_t n = std::min(scratch.size(), source.sizes[part] - pos);
            if (!source.read(part, pos, scratch.data(), n)) {
                error = source.error();
                return false;
            }
            h.update(scratch.data(), n);
            pos += n;
        }
    }
    hash = h.digest();
    return true;
}

#if defined(STRATA_HAS_KV_EXT)
namespace {
using conversation_detail::Layout;
using conversation_detail::layout;
using conversation_detail::pools;
using conversation_detail::transfer;
using conversation_detail::valid;
using strata::kernels::KvExtState;
using strata::kernels::kv_ext_group_size;
using strata::kernels::kv_ext_retained_lower_bound;
using strata::kernels::kv_ext_sealed_until;

ExtendedKvMetadata extended_metadata(const QsaState& st, const Layout& l, uint32_t end, uint32_t valid_from) {
    const auto& ext = *st.extended;
    const auto& d = ext.binding;
    const auto* format = kv_ext_traits(static_cast<KvExtFormat>(d.format));
    const uint32_t group = kv_ext_group_size(d);
    const uint32_t sealed = group ? kv_ext_sealed_until(end, d.tail_tokens, group) : 0;
    const uint64_t groups = group ? sealed / group : 0;
    return {kExtendedKvMetadataVersion, uint16_t(group ? strata::kernels::kv_ext_kvarn_record_version : 0u),
            format ? format->wire_id : UINT32_MAX, d.basis_flags, d.iterations, d.tail_tokens, d.rewind_horizon, group,
            end, sealed, valid_from,
            group ? groups * ext.layout.k_group_bytes : l.data + l.scales,
            group ? groups * ext.layout.v_group_bytes : l.value_data + l.value_scales};
}

bool extended_state(const QsaState& st, KvExtState& state, std::string& error) {
    return transfer(&state, st.extended->binding.state, sizeof(state), error) &&
           (!state.status || extended_error(error, "state has an asynchronous error"));
}

bool extended_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                       int64_t upto, bool index, ExtendedKvView& view, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    if (!view.bind(image, upto) || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim || image.pooled.size() != l.pooled)
        return extended_error(error, "image geometry or payload size differs");
    const auto m = extended_metadata(st, l, (uint32_t) upto, view.metadata.valid_from);
    if (std::memcmp(&m, &view.metadata, sizeof(m)) != 0)
        return extended_error(error, "image policy differs");
    if (!finite_exact_rows(image, view)) return extended_error(error, "nonfinite exact row");
    return true;
}

struct KvReadSpan { const uint8_t* data; size_t bytes; };

void standard_body_spans(std::vector<KvReadSpan>& spans, const void* pool, size_t bytes, uint32_t end) {
    if (!bytes) return;
    const auto* data = static_cast<const uint8_t*>(pool);
    const uint32_t remainder = end % 4;
    if (!remainder) { spans.push_back({data, bytes}); return; }
    const size_t row_bytes = bytes / (((uint64_t{end} + 3) & ~uint64_t{3}) * 2);
    const size_t last_page = bytes - 8 * row_bytes;
    spans.push_back({data, last_page});
    for (size_t h = 0; h < 2; ++h) {
        spans.push_back({data + last_page + h * 4 * row_bytes, remainder * row_bytes});
        spans.push_back({nullptr, (4 - remainder) * row_bytes});
    }
}

} // namespace

bool kv_ext_snapshot_source(SessionKvSource& out, const QsaState& st, const ModelGeometry& g, int64_t upto,
                     bool index, std::string& error) {
    if (!st.extended) return extended_error(error, "missing snapshot binding");
    Layout l{};
    KvExtState state{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error) || !extended_state(st, state, error))
        return false;
    if (state.committed_end != upto) return extended_error(error, "extent differs from the committed frontier");
    const auto m = extended_metadata(st, l, (uint32_t) upto, state.tail_valid_from);
    std::array<uint64_t, 4> lens{};
    if (!session_extended_kv_sizes(m, upto, lens) ||
        state.sealed_until != m.sealed)
        return extended_error(error, "has an invalid committed frontier");
    const auto& d = st.extended->binding;
    std::array<std::vector<KvReadSpan>, 5> spans;
    if (m.group) {
        spans[0].push_back({static_cast<const uint8_t*>(d.k_records), lens[0]});
        spans[1].push_back({static_cast<const uint8_t*>(d.v_records), lens[1]});
    } else {
        const auto body = pools(st);
        standard_body_spans(spans[0], body[0], l.data, m.end);
        standard_body_spans(spans[0], body[2], l.scales, m.end);
        standard_body_spans(spans[1], body[1], l.value_data, m.end);
        standard_body_spans(spans[1], body[3], l.value_scales, m.end);
    }
    if (lens[2]) {
        const uint32_t slot = m.valid_from & d.ring_mask;
        const size_t first = std::min<uint64_t>(lens[2], (uint64_t{d.ring_mask} + 1 - slot) * 1024);
        for (size_t i = 2; i < lens.size(); ++i) {
            const auto* ring = reinterpret_cast<const uint8_t*>(i == 2 ? d.k_ring : d.v_ring);
            spans[i] = {{ring + uint64_t{slot} * 1024, first}, {ring, lens[i] - first}};
        }
    }
    spans[4].push_back({reinterpret_cast<const uint8_t*>(st.idx_pooled), l.pooled});
    SessionKvSource layer;
    layer.format = kExtendedConversationKv;
    layer.extended = m;
    layer.cells = l.cells; layer.heads = g.n_head_kv; layer.head_dim = g.head_dim;
    layer.page_size = l.page_size; layer.pooled_rows = l.pooled_rows; layer.idx_dim = g.idx_key_dim;
    std::copy(lens.begin(), lens.end(), layer.sizes.begin());
    layer.sizes[4] = l.pooled;
    const auto sizes = layer.sizes;
    auto why = std::make_shared<std::string>();
    layer.read = [spans = std::move(spans), sizes, why](size_t part, size_t offset, void* dst, size_t n) {
        if (part >= spans.size() || offset > sizes[part] || n > sizes[part] - offset)
            return extended_error(*why, "read is out of range");
        auto* data = static_cast<uint8_t*>(dst);
        for (const auto& span : spans[part]) {
            if (offset >= span.bytes) { offset -= span.bytes; continue; }
            const size_t count = std::min(n, span.bytes - offset);
            if (span.data) {
                if (!transfer(data, span.data + offset, count, *why)) return false;
            } else {
                std::memset(data, 0, count);
            }
            data += count;
            n -= count;
            offset = 0;
            if (!n) return true;
        }
        return !n || extended_error(*why, "read is incomplete");
    };
    layer.error = [why] { return *why; };
    out = std::move(layer);
    return true;
}

// The image carries canonical records only. Rewinding can later reseal
// the same logical group with a different suffix, so retire both caches.
static bool invalidate_cache(const QsaState& st, std::string& error) {
    const auto& ext = *st.extended;
    if (!ext.cache.pages) return true;
    strata::kernels::kv_stream_invalidate(st.map, nullptr);
    if ((ext.layout.groups && cudaMemset(ext.cache.valid, 0, ext.layout.groups * sizeof(uint32_t)) != cudaSuccess) ||
        cudaStreamSynchronize(nullptr) != cudaSuccess)
        return extended_error(error, "cannot invalidate streaming cache");
    return true;
}

bool kv_ext_snapshot_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                      int64_t captured, int64_t upto, bool index, std::string& error, const ExtendedKvView* exchanged) {
    ExtendedKvView view;
    uint32_t from = 0;
    // Host swap validated the original image before reserving or exchanging
    // its segmented bodies. Their sizes can now differ from the wire header.
    if (exchanged) view = *exchanged;
    else if (!extended_validate(image, st, g, captured, index, view, error)) return false;
    const auto& m = view.metadata;
    if (!extended_prefix(m, (uint32_t) upto, from))
        return extended_error(error, "prefix originals were recycled");
    Layout cap{}, l{};
    if (!layout(st, g, captured, index, cap, error) || !layout(st, g, upto, index, l, error)) return false;
    KvExtState previous{};
    const auto& d = st.extended->binding;
    if (!transfer(&previous, d.state, sizeof(previous), error) || previous.epoch == UINT32_MAX)
        return extended_error(error, "cannot restore the destination epoch");
    auto to_device = [&](size_t part, size_t offset, void* dst, size_t bytes) {
        if (!bytes) return true;
        if (image.landing && (image.staged_parts & (1u << part))) {
            if (const auto* slot = conversation_detail::extended_slot(image, part, offset + bytes))
                return transfer(dst, slot + offset, bytes, error);
            if (image.landing->load() == ConversationKv::Landing::pending) conversation_park_join();
            if (image.landing->load() != ConversationKv::Landing::ready)
                return extended_error(error, "asynchronous park failed");
        }
        const auto [buffer, base] = view.part(image, part);
        return buffer->visit(base + offset, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return transfer(static_cast<uint8_t*>(dst) + (at - base - offset), p, n, error);
        });
    };
    const auto end = (uint32_t) upto;
    const uint32_t sealed = kv_ext_sealed_until(end, m.tail, m.group);
    if (m.group) {
        if (!invalidate_cache(st, error)) return false;
        const auto& layout = st.extended->layout;
        const uint64_t groups = sealed / m.group;
        if (!exchanged && (!to_device(0, 0, d.k_records, groups * layout.k_group_bytes) ||
                           !to_device(1, 0, d.v_records, groups * layout.v_group_bytes))) return false;
    } else {
        const auto body = pools(st);
        if (!to_device(0, 0, body[0], l.data) || !to_device(1, 0, body[1], l.value_data) ||
            !to_device(0, cap.data, body[2], l.scales) || !to_device(1, cap.value_data, body[3], l.value_scales))
            return false;
    }
    if (end > from) {
        const size_t bytes = uint64_t{end - from} * 1024;
        const size_t offset = uint64_t{from - m.valid_from} * 1024;
        const uint32_t slot = from & d.ring_mask;
        const size_t first = std::min<uint64_t>(bytes, (uint64_t{d.ring_mask} + 1 - slot) * 1024);
        for (size_t part = 2; part < 4; ++part) {
            auto* ring = reinterpret_cast<uint8_t*>(part == 2 ? d.k_ring : d.v_ring);
            if (!to_device(part, offset, ring + uint64_t{slot} * 1024, first) ||
                !to_device(part, offset + first, ring, bytes - first)) return false;
        }
    }
    if (!to_device(4, 0, st.idx_pooled, l.pooled)) return false;
    const KvExtState state{end, sealed, from, previous.epoch + 1, end, sealed, 0, 0};
    return transfer(d.state, &state, sizeof(state), error);
}

bool kv_ext_snapshot_capture(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error, int64_t unchanged_tokens,
                             size_t* reused_bytes) {
    SessionKvSource source;
    if (!kv_ext_snapshot_source(source, st, g, upto, index, error)) return false;
    std::array<size_t, 5> keep{};
    if (unchanged_tokens) {
        if (image.landing && image.landing->load() != ConversationKv::Landing::ready)
            return extended_error(error, "reused asynchronous park is incomplete");
        ExtendedKvView previous;
        if (unchanged_tokens < 0 || unchanged_tokens > upto ||
            !image.k_scale.read(&previous.metadata, 0, sizeof(previous.metadata)) ||
            unchanged_tokens > previous.metadata.end)
            return extended_error(error, "invalid unchanged prefix");
        if (!extended_validate(image, st, g, previous.metadata.end, index, previous, error)) return false;
        // Keep only complete, immutable groups or pages. Legacy scales trail
        // the data and can move on growth. The exact ring always moves.
        Layout prefix{};
        const int64_t whole = unchanged_tokens / source.page_size * source.page_size;
        if (!layout(st, g, whole, index, prefix, error)) return false;
        if (source.extended->group) {
            const auto m = extended_metadata(st, prefix, (uint32_t) whole, 0);
            keep[0] = m.k_body;
            keep[1] = m.v_body;
        } else {
            keep[0] = prefix.data;
            keep[1] = prefix.value_data;
        }
        if (index && prefix.pooled_rows)
            keep[4] = size_t(prefix.pooled_rows - 1) * g.idx_key_dim * sizeof(float);
    }
    image.format = source.format; image.cells = source.cells; image.heads = source.heads;
    image.head_dim = source.head_dim; image.page_size = source.page_size;
    image.pooled_rows = source.pooled_rows; image.idx_dim = source.idx_dim;
    ExtendedKvView view{*source.extended, {}};
    std::copy_n(source.sizes.begin(), view.sizes.size(), view.sizes.begin());
    ExtendedKvView::allocate(image, view.metadata, view.sizes, source.sizes[4]);
    if (!conversation_detail::park_extended(image, st, keep, error)) return false;
    for (size_t part = 0; part < source.sizes.size(); ++part) {
        if (image.staged_parts & (1u << part)) {
            if (reused_bytes) *reused_bytes += keep[part];
            continue;
        }
        const auto [buffer, offset] = view.part(image, part);
        if (!buffer->visit(offset + keep[part], source.sizes[part] - keep[part],
                [&](uint8_t* p, size_t n, size_t at) { return source.read(part, at - offset, p, n); })) {
            error = source.error();
            return false;
        }
        if (reused_bytes) *reused_bytes += keep[part];
    }
    return true;
}

bool kv_ext_snapshot_totals(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index,
                            std::array<size_t, 5>& totals, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const auto& d = st.extended->binding;
    const auto end = (uint32_t) upto;
    const auto m = extended_metadata(st, l, end, kv_ext_retained_lower_bound(end,
                                     d.tail_tokens, d.rewind_horizon, kv_ext_group_size(d)));
    std::array<uint64_t, 4> parts{};
    if (!session_extended_kv_sizes(m, end, parts)) return extended_error(error, "byte estimate is invalid");
    totals = {parts[0], parts[1], sizeof(m) + parts[2], parts[3], l.pooled};
    return true;
}

bool kv_ext_snapshot_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                           int64_t upto, bool index, size_t& bytes, std::string& error) {
    std::array<size_t, 5> totals{};
    if (!kv_ext_snapshot_totals(st, g, upto, index, totals, error)) return false;
    const std::array<const ConversationBuffer*, 5> buffers{&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < totals.size(); ++i) {
        const size_t peak = buffers[i]->allocation_peak(totals[i]);
        if (peak == SIZE_MAX || !conversation_detail::add(bytes, peak))
            return extended_error(error, "byte estimate overflowed");
    }
    return true;
}

bool kv_ext_snapshot_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    ExtendedKvView view;
    return extended_validate(image, st, g, upto, index, view, error);
}

static bool read_rewind_bounds(const QsaState& st, KvExtState& state, ExtendedKvMetadata& m, std::string& error) {
    if (!st.extended) return extended_error(error, "binding is missing for rewind");
    if (!extended_state(st, state, error)) return false;
    const auto& d = st.extended->binding;
    m.end = state.committed_end;
    m.valid_from = state.tail_valid_from;
    m.group = kv_ext_group_size(d);
    m.tail = d.tail_tokens;
    m.rewind = d.rewind_horizon;
    if (state.epoch == UINT32_MAX) return extended_error(error, "rewind epoch exhausted");
    if (m.end > st.max_cells || state.sealed_until != kv_ext_sealed_until(m.end, m.tail, m.group) ||
        m.valid_from < kv_ext_retained_lower_bound(m.end, m.tail, m.rewind, m.group) ||
        m.valid_from > kv_ext_retained_lower_bound(m.end, m.tail, 0, m.group))
        return extended_error(error, "invalid rewind frontier");
    return true;
}

bool KvRewindBounds::collect(const SessionState& ss, std::string& error) {
    for (int64_t j = 0; j < ss.owned_qsa_count; ++j) {
        if (!ss.qsa_states) return extended_error(error, "binding is missing for rewind");
        KvExtState state{};
        ExtendedKvMetadata m{};
        if (!read_rewind_bounds(ss.qsa_states[ss.qsa_ord0 + j], state, m, error)) return false;
        layers_.push_back(m);
    }
    return true;
}

// Direction-independent main/slot transfer. Copy the authoritative
// records and valid exact rows, never a transient physical page table.
bool kv_ext_copy(const QsaState& src, const QsaState& dst, const ModelGeometry& g,
                 int64_t upto, bool index, std::string& error) {
    const auto& a = src.extended->binding;
    const auto& b = dst.extended->binding;
    if (!kv_ext_group_size(a) || a.format != b.format || a.record_bytes != b.record_bytes ||
        a.tail_tokens != b.tail_tokens || a.iterations != b.iterations || a.basis_flags != b.basis_flags ||
        a.rewind_horizon != b.rewind_horizon || a.ring_mask != b.ring_mask || a.state == b.state)
        return extended_error(error, "incompatible slot bindings");
    Layout from{}, to{};
    KvExtState state{}, previous{};
    ExtendedKvMetadata meta{};
    if (!layout(src, g, upto, index, from, error) || !layout(dst, g, upto, index, to, error) ||
        !valid(src, from, upto, error) || !valid(dst, to, upto, error) ||
        !read_rewind_bounds(src, state, meta, error) ||
        !transfer(&previous, b.state, sizeof(previous), error)) return false;
    uint32_t lower = 0;
    if (!extended_prefix(meta, (uint32_t) upto, lower) || previous.epoch == UINT32_MAX)
        return extended_error(error, "slot prefix requires recycled rows or a fresh epoch");
    const auto end = (uint32_t) upto;
    const auto sealed = kv_ext_sealed_until(end, meta.tail, meta.group);
    const auto groups = sealed / meta.group;
    const auto& layout = src.extended->layout;
    if (!invalidate_cache(dst, error)) return false;
    if (groups && (!transfer(b.k_records, a.k_records, groups * layout.k_group_bytes, error) ||
                   !transfer(b.v_records, a.v_records, groups * layout.v_group_bytes, error))) return false;
    for (uint32_t pos = lower; pos < end;) {
        const uint32_t slot = pos & a.ring_mask;
        const auto rows = std::min(end - pos, a.ring_mask + 1 - slot);
        const auto offset = uint64_t{slot} * 512;
        if (!transfer(b.k_ring + offset, a.k_ring + offset, size_t(rows) * 1024, error) ||
            !transfer(b.v_ring + offset, a.v_ring + offset, size_t(rows) * 1024, error)) return false;
        pos += rows;
    }
    if (from.pooled && !transfer(dst.idx_pooled, src.idx_pooled, from.pooled, error)) return false;
    const KvExtState next{end, sealed, lower, previous.epoch + 1, end, sealed, 0, 0};
    return transfer(b.state, &next, sizeof(next), error);
}

static bool rewind_extended_layer(const QsaState& st, uint32_t upto, bool publish, std::string& error) {
    KvExtState state{};
    ExtendedKvMetadata m{};
    if (!read_rewind_bounds(st, state, m, error)) return false;
    if (upto == state.committed_end) return true;
    uint32_t from = 0;
    if (!extended_prefix(m, upto, from))
        return extended_error(error, "checkpoint requires recycled exact rows");
    if (!publish) return true;
    if (!invalidate_cache(st, error)) return false;
    const auto sealed = kv_ext_sealed_until(upto, m.tail, m.group);
    const KvExtState next{upto, sealed, from, state.epoch + 1, upto, sealed, 0, 0};
    return transfer(st.extended->binding.state, &next, sizeof(next), error);
}

void kv_ext_snapshot_read_limit(SessionReadLimits& limits, size_t layer, const QsaState& st) {
    if (!st.extended) return;
    limits.max_kv_extension_bytes.resize(limits.max_kv_layers, 0);
    const auto& d = st.extended->binding;
    const auto& layout = st.extended->layout;
    const auto& body = limits.max_kv_bytes[layer];
    limits.max_kv_extension_bytes[layer] = sizeof(ExtendedKvMetadata) + layout.ring_bytes +
        (d.record_bytes ? layout.k_plane_bytes + layout.v_plane_bytes : body[0] + body[1] + body[2] + body[3]);
    ExtendedKvMetadata policy{};
    const auto* format = kv_ext_traits(static_cast<KvExtFormat>(d.format));
    policy.format = format ? format->wire_id : UINT32_MAX;
    policy.basis = d.basis_flags;
    policy.iterations = d.iterations;
    policy.tail = d.tail_tokens;
    policy.rewind = d.rewind_horizon;
    limits.extended_policy = policy;
}

bool conversation_kv_rewind_session(const SessionState& ss, uint32_t upto, bool publish, std::string& error) {
    if (!qsa_kv_extended()) return true;
    for (int64_t j = 0; j < ss.owned_qsa_count; ++j) {
        if (!ss.qsa_states || !ss.qsa_states[ss.qsa_ord0 + j].extended)
            return extended_error(error, "binding is missing for rewind");
        if (!rewind_extended_layer(ss.qsa_states[ss.qsa_ord0 + j], upto, publish, error)) return false;
    }
    return true;
}

bool kv_ext_snapshot_backup(std::optional<SavedConversation>& backup, const ConversationView& current,
                            const SessionState& ss, const ModelGeometry& g, const QsaState* draft,
                            uint64_t ram_floor, const KvExtSnapshotPhase& phase, SessionError& kind,
                            std::string& error) {
    size_t bytes = 0;
    if (!conversation_snapshot_bytes(current, ss, g, draft, bytes, error)) return false;
    const auto mem = sample_host_memory();
    if (!conversation_memory_admit(mem ? std::optional<uint64_t>(mem->available) : std::nullopt, bytes, ram_floor)) {
        kind = SessionError::memory;
        error = "not enough RAM to preserve the active extended KV session";
        return false;
    }
    phase("preserve active session", bytes);
    try {
        backup.emplace();
        return conversation_snapshot_save(*backup, current, ss, g, draft, error);
    } catch (const std::bad_alloc&) {
        kind = SessionError::memory;
        error = "could not preserve the active extended KV session";
        return false;
    }
}

bool kv_ext_snapshot_rollback(const std::optional<SavedConversation>& backup, SessionState& ss,
                              const ModelGeometry& g, const QsaState* draft, void* stream,
                              const KvExtSnapshotPhase& phase, std::string& error) {
    if (backup) {
        phase("rollback", backup->bytes());
        return conversation_snapshot_restore(*backup, ss, g, draft, error) == ConversationRestore::restored;
    }
    session_zero(ss, g, nullptr, stream);
    return cudaDeviceSynchronize() == cudaSuccess;
}
#else
bool kv_ext_snapshot_capture(ConversationKv&, const QsaState&, const ModelGeometry&,
                             int64_t, bool, std::string& error, int64_t, size_t*) {
    return extended_error(error, "requires CUDA");
}
bool kv_ext_snapshot_source(SessionKvSource&, const QsaState&, const ModelGeometry&,
                            int64_t, bool, std::string& error) {
    return extended_error(error, "requires CUDA");
}
bool kv_ext_snapshot_validate(const ConversationKv&, const QsaState&, const ModelGeometry&,
                              int64_t, bool, std::string& error) {
    return extended_error(error, "requires CUDA");
}
bool kv_ext_snapshot_restore(const ConversationKv&, const QsaState&, const ModelGeometry&,
                             int64_t, int64_t, bool, std::string& error, const ExtendedKvView*) {
    return extended_error(error, "requires CUDA");
}
bool kv_ext_snapshot_totals(const QsaState&, const ModelGeometry&, int64_t, bool,
                            std::array<size_t, 5>&, std::string& error) {
    return extended_error(error, "requires CUDA");
}
bool kv_ext_snapshot_bytes(const ConversationKv&, const QsaState&, const ModelGeometry&,
                           int64_t, bool, size_t&, std::string& error) {
    return extended_error(error, "requires CUDA");
}
bool KvRewindBounds::collect(const SessionState&, std::string& error) {
    return extended_error(error, "requires CUDA");
}
bool conversation_kv_rewind_session(const SessionState&, uint32_t, bool, std::string& error) {
    return extended_error(error, "requires CUDA");
}
bool kv_ext_snapshot_backup(std::optional<SavedConversation>&, const ConversationView&,
                            const SessionState&, const ModelGeometry&, const QsaState*, uint64_t,
                            const KvExtSnapshotPhase&, SessionError&, std::string& error) {
    return extended_error(error, "requires CUDA");
}
bool kv_ext_snapshot_rollback(const std::optional<SavedConversation>&, SessionState&,
                              const ModelGeometry&, const QsaState*, void*,
                              const KvExtSnapshotPhase&, std::string& error) {
    return extended_error(error, "requires CUDA");
}
#endif // STRATA_HAS_KV_EXT

} // namespace strata::core
