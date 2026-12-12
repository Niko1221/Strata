#pragma once
// Runtime provenance for a conversation restored from a v2 delta store.  It is never serialized into a v1
// session file; the v2 spill sidecar may store it.  Defined here so both SavedConversation/ConversationKvReuse
// and the delta store can use one type without a header cycle.
#include <cstdint>
#include <vector>

namespace strata::core {

struct StoreId {
    uint64_t lo = 0, hi = 0;
    bool zero() const { return lo == 0 && hi == 0; }
    bool operator==(const StoreId&) const = default;
};

struct ChainPoint {
    uint64_t tokens = 0;
    uint64_t kv_chain_id = 0;
    uint64_t token_chain_hash = 0;
};

struct StoreProvenance {
    StoreId store_id;
    uint64_t base_image_id = 0;    // branch head commit id at restore/append time
    uint64_t head_tokens = 0;      // prefix the live K/V covers
    uint64_t head_kv_chain_id = 0; // kv_chain_id(head_tokens)
    uint64_t first_dirty = 0;      // first token that may have been rewritten
    std::vector<ChainPoint> chain; // state-backed checkpoints <= head_tokens
    bool proves_prefix() const {
        return !store_id.zero() && base_image_id != 0 && head_kv_chain_id != 0 && head_tokens > 0 &&
               first_dirty >= head_tokens;
    }
    bool same_head(uint64_t store_head_tokens) const {
        return proves_prefix() && head_tokens == store_head_tokens;
    }
    bool proves_branch_at(uint64_t D) const {
        if (store_id.zero() || first_dirty < D || D == 0) return false;
        for (const auto& p : chain)
            if (p.tokens == D && p.kv_chain_id != 0) return true;
        return false;
    }
};

}  // namespace strata::core
