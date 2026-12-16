#pragma once

#include "strata/core/shared_kv_plan.hpp"

#include <sycl/sycl.hpp>

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

struct ModelGeometry;
struct QsaState;
struct SessionState;

/// One set of physical INT8 K/V pages for all QSA layers. Each session
/// has a separate page table and retains its own indexer and recurrent state.
struct SharedKvArena {
    SharedKvArena(const ModelGeometry& geometry, int64_t cells, sycl::queue& queue);
    ~SharedKvArena();
    SharedKvArena(const SharedKvArena&) = delete;
    SharedKvArena& operator=(const SharedKvArena&) = delete;

    uint8_t* array(int64_t layer, size_t part) const;
    uint8_t* snapshot_scratch() const { return memory + layer_bytes * layers; }
    static constexpr size_t snapshot_bytes = size_t{8} << 20;
    void report() const;

    sycl::queue& queue;
    SharedKvPageCore pages;
    // Serving thread drains the in-flight snapshot before a failed allocation
    // is retried. The worker never changes page allocator state.
    std::function<void()> reclaim_snapshot_pages;
    bool share_checkpoint_state = false;
    std::array<size_t, 4> page_bytes{};
    std::array<size_t, 4> offsets{};
    int64_t layers = 0;
    size_t layer_bytes = 0;
    uint8_t* memory = nullptr;
};

struct SharedKvSlot {
    SharedKvSlot(std::shared_ptr<SharedKvArena> arena, int64_t max_pages);
    ~SharedKvSlot();

    SharedKvSlot(const SharedKvSlot&) = delete;
    SharedKvSlot& operator=(const SharedKvSlot&) = delete;

    void publish(int64_t begin, int64_t end, sycl::queue& queue);
    void truncate(int64_t cells, sycl::queue& queue);
    bool prepare(int64_t start, int64_t count, sycl::queue& queue, std::string& error);
    bool share(const SharedKvSlot& from, int64_t cells, sycl::queue& queue, std::string& error);

    std::shared_ptr<SharedKvArena> arena;
    std::vector<int32_t> table;
    int64_t active = 0;
    int32_t* device_table = nullptr;
};

// The SYCL slot owns a page table even when it borrows physical pages.
uint64_t qsa_slot_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells, bool shared_kv);
uint64_t qsa_slot_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                             const QsaState* share_rope, int64_t ring_cells, SharedKvSlot* shared_kv,
                             int64_t shared_layer);

bool shared_kv_copy_session(const SessionState& from, SessionState& to, int64_t cells, std::string& error);

}  // namespace strata::core
