// SYCL integration of the shared QSA KV page allocator from Strata PR 9141.
#include "strata/core/shared_kv.hpp"

#include "strata/core/session.hpp"
#include "strata/kernels/qsa.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace strata::core {

SharedKvArena::SharedKvArena(const ModelGeometry& g, int64_t cells, sycl::queue& q) : queue(q) {
    const int64_t page_size = strata::kernels::qsa_real_shapes().page_size;
    pages.init((cells + page_size - 1) / page_size, page_size);
    layers = g.n_qsa_layers();
    const size_t bytes = page_size * g.n_head_kv * g.head_dim;
    page_bytes = {bytes, bytes, bytes / 32, bytes / 32};
    for (size_t part = 0; part < page_bytes.size(); ++part) {
        offsets[part] = layer_bytes;
        layer_bytes += (page_bytes[part] * pages.total_pages + 255) & ~size_t{255};
    }
    memory = sycl::malloc_device<uint8_t>(layer_bytes * layers + snapshot_bytes, queue);
    if (!memory) throw std::bad_alloc();
}

SharedKvArena::~SharedKvArena() {
    if (memory) sycl::free(memory, queue);
}

uint8_t* SharedKvArena::array(int64_t layer, size_t part) const {
    return memory + layer * layer_bytes + offsets[part];
}

void SharedKvArena::report() const {
    std::fprintf(stderr,
                 "strata shared KV: %lld/%lld physical pages live, peak %lld, %zu MiB; "
                 "%llu prefix shares (%llu pages), %llu CoW copies\n",
                 static_cast<long long>(pages.used_pages),
                 static_cast<long long>(pages.total_pages),
                 static_cast<long long>(pages.peak_used_pages), (layer_bytes * layers) >> 20,
                 static_cast<unsigned long long>(pages.prefix_share_calls),
                 static_cast<unsigned long long>(pages.prefix_shared_pages),
                 static_cast<unsigned long long>(pages.cow_page_copies));
}

SharedKvSlot::SharedKvSlot(std::shared_ptr<SharedKvArena> a, int64_t max_pages)
    : arena(std::move(a)), table(static_cast<size_t>(max_pages), -1) {}

SharedKvSlot::~SharedKvSlot() {
    arena->pages.release_from(table.data(), active, 0);
}

void SharedKvSlot::publish(int64_t begin, int64_t end, sycl::queue& q) {
    if (begin < end)
        q.memcpy(device_table + begin, table.data() + begin, (end - begin) * sizeof(int32_t)).wait_and_throw();
}

void SharedKvSlot::truncate(int64_t cells, sycl::queue& q) {
    const int64_t keep = (cells + arena->pages.page_size - 1) / arena->pages.page_size;
    if (keep >= active) return;
    const int64_t previous = active;
    arena->pages.release_from(table.data(), active, keep);
    publish(keep, previous, q);
}

bool SharedKvSlot::prepare(int64_t start, int64_t count, sycl::queue& q, std::string& error) {
    if (count == 0) return true;
    auto result = arena->pages.prepare_write(table.data(), table.size(), active, start, count, error);
    if (!result.ok && arena->reclaim_snapshot_pages) {
        arena->reclaim_snapshot_pages();
        error.clear();
        result = arena->pages.prepare_write(table.data(), table.size(), active, start, count, error);
    }
    if (!result.ok) return false;
    for (const auto& split : result.cow_copies)
        for (int64_t layer = 0; layer < arena->layers; ++layer)
            for (size_t part = 0; part < arena->page_bytes.size(); ++part) {
                uint8_t* buffer = arena->array(layer, part);
                const size_t bytes = arena->page_bytes[part];
                q.memcpy(buffer + split.dst * bytes, buffer + split.src * bytes, bytes);
            }
    publish(result.dirty_lo, result.dirty_hi + 1, q);
    return true;
}

bool SharedKvSlot::share(const SharedKvSlot& from, int64_t cells, sycl::queue& q, std::string& error) {
    if (this == &from) return true;
    if (arena != from.arena) {
        error = "shared KV: cannot share between pools";
        return false;
    }
    const int64_t previous = active;
    int64_t shared = 0;
    if (!arena->pages.share_prefix(from.table.data(), from.table.size(), table.data(), table.size(),
                                   active, cells, shared, error))
        return false;
    publish(0, std::max(previous, shared), q);
    return true;
}

bool shared_kv_copy_session(const SessionState& from, SessionState& to, int64_t cells, std::string& error) {
    auto& q = from.shared_kv->arena->queue;
    if (!to.shared_kv->share(*from.shared_kv, cells, q, error)) return false;
    const auto& s = strata::kernels::qsa_real_shapes();
    if (cells <= 0) return true;
    const size_t bytes = (cells / s.idx_block + 1) * s.idx_dim * sizeof(float);
    for (int64_t i = 0; i < from.qsa_alloc; ++i) {
        const QsaState& source = from.qsa_states[from.qsa_ord0 + i];
        QsaState& target = to.qsa_states[to.qsa_ord0 + i];
        q.memcpy(target.idx_pooled, source.idx_pooled, bytes);
    }
    q.wait_and_throw();
    return true;
}

}  // namespace strata::core
