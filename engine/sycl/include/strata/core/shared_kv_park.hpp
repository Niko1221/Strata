#pragma once

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/shared_kv.hpp"

#include <future>

namespace strata::core {

ConversationKvReuse shared_kv_park_prefix(const std::vector<ConversationKv>& donor, int64_t tokens);
std::vector<uint64_t> shared_kv_park_versions(const SessionState& session, int64_t tokens);
/// One park in flight. The service thread owns the page lease. A worker reads
/// from its frozen mapping and fills an image that is published only after join.
struct SharedKvPark {
    SharedKvPark(const SharedKvSlot& source, sycl::queue& copy, int64_t cells, int64_t keep,
                 std::string& error);
    ~SharedKvPark();
    SharedKvPark(const SharedKvPark&) = delete;
    SharedKvPark& operator=(const SharedKvPark&) = delete;

    bool valid() const { return pinned && scratch && device_table; }

    sycl::queue gather;
    sycl::queue& copy;
    SharedKvSlot lease;
    uint8_t* pinned = nullptr;
    uint8_t* scratch = nullptr;
    int32_t* device_table = nullptr;
    SavedConversation image;
    size_t reused_bytes = 0;
    size_t copied_bytes = 0;
    double copy_ms = 0;
    double metadata_ms = 0;
    double checkpoint_ms = 0;
    double pooled_ms = 0;
    std::string error;
    std::future<bool> work;
};

bool shared_kv_save_layer(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                           int64_t tokens, int64_t keep, bool borrowed, size_t* reused, std::string& error,
                           SharedKvPark* park = nullptr, bool pooled_only = false);
bool shared_kv_park_submit(SharedKvPark& park, const ConversationView& view, const SessionState& session,
                            const ModelGeometry& g, ConversationKvReuse reuse, std::string& error);
} // namespace strata::core
