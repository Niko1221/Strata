#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels { struct KvExtPolicy; }

namespace strata::core {

class ConversationBuffer;
struct ConversationKv;
struct ConversationView;
struct SavedConversation;
struct QsaState;
struct ModelGeometry;
struct SessionState;
struct SessionKvSource;
struct SessionReadLimits;
struct SessionConfig;
class SessionIdentityBuilder;
enum class SessionError;

inline constexpr uint32_t kExtendedSessionVersion = 2;
inline constexpr int kExtendedConversationKv = 256;
inline constexpr uint16_t kExtendedKvMetadataVersion = 3;

// Fixed little-endian wire layout. Device addresses and pending state stay in memory.
struct ExtendedKvMetadata {
    uint16_t version = kExtendedKvMetadataVersion, record_version = 0;
    uint32_t format = 0, basis = 0, iterations = 0;
    uint32_t tail = 0, rewind = 0, group = 0;
    uint32_t end = 0, sealed = 0, valid_from = 0;
    uint64_t k_body = 0, v_body = 0;
};
static_assert(sizeof(ExtendedKvMetadata) == 56 && offsetof(ExtendedKvMetadata, k_body) == 40);

bool session_extended_kv_sizes(const ExtendedKvMetadata& meta, uint64_t expected_end,
                               std::array<uint64_t, 4>& sizes);

struct ExtendedKvView {
    ExtendedKvMetadata metadata{};
    std::array<uint64_t, 4> sizes{};
    bool bind(const ConversationKv& layer, uint64_t expected_end);
    std::pair<const ConversationBuffer*, size_t> part(const ConversationKv& layer, size_t index) const;
    std::pair<ConversationBuffer*, size_t> part(ConversationKv& layer, size_t index) const;
    static void allocate(ConversationKv& layer, const ExtendedKvMetadata& meta,
                         const std::array<uint64_t, 4>& sizes, size_t pooled);
};

using KvExtWriteHeader = std::function<void(const ExtendedKvMetadata&)>;
bool write_kv_ext(const ConversationKv& layer, uint64_t end, const KvExtWriteHeader& header,
                  const std::function<void(const ConversationBuffer&, size_t, size_t, bool)>& part);
bool write_kv_ext(const SessionKvSource& layer, uint64_t end, const KvExtWriteHeader& header,
                  const std::function<void(size_t, bool)>& part);

bool read_kv_ext(ConversationKv& layer, uint64_t end, uint32_t version, const SessionReadLimits& limits,
                 size_t layer_number, const uint64_t& remaining, const std::function<bool(void*, size_t)>& raw,
                 const std::function<bool(uint64_t&, uint64_t)>& count, const std::function<bool(const char*)>& fail);
bool kv_ext_layer_expected(const SessionReadLimits& limits, size_t layer);
void add_kv_ext_fingerprint(SessionIdentityBuilder& builder, const SessionConfig& config);
void set_kv_ext_snapshot_config(SessionConfig& config, const kernels::KvExtPolicy& policy);

bool kv_ext_snapshot_capture(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error, int64_t unchanged_tokens = 0,
                             size_t* reused_bytes = nullptr);
bool kv_ext_copy(const QsaState& src, const QsaState& dst, const ModelGeometry& g,
                 int64_t upto, bool index, std::string& error);
bool kv_ext_snapshot_source(SessionKvSource& out, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, std::string& error);
bool kv_ext_snapshot_hash(const QsaState& st, const ModelGeometry& g, int64_t upto,
                          std::array<uint8_t, 65536>& scratch, uint64_t& hash, std::string& error);
bool kv_ext_snapshot_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error);
bool kv_ext_snapshot_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t captured, int64_t upto, bool index, std::string& error,
                             const ExtendedKvView* exchanged = nullptr);
bool kv_ext_snapshot_totals(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index,
                            std::array<size_t, 5>& totals, std::string& error);
bool kv_ext_snapshot_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                           int64_t upto, bool index, size_t& bytes, std::string& error);
void kv_ext_snapshot_read_limit(SessionReadLimits& limits, size_t layer, const QsaState& st);
// Gather once on each owning device. Candidate selection can then distinguish
// missing history from a failed state read without re-reading every layer.
class KvRewindBounds {
public:
    bool collect(const SessionState& session, std::string& error);
    bool available(uint32_t upto) const;
private:
    std::vector<ExtendedKvMetadata> layers_;
};
bool conversation_kv_rewind_session(const SessionState& session, uint32_t upto, bool publish, std::string& error);

using KvExtSnapshotPhase = std::function<void(const char*, uint64_t)>;
bool kv_ext_snapshot_backup(std::optional<SavedConversation>& backup, const ConversationView& current,
                            const SessionState& ss, const ModelGeometry& g, const QsaState* draft,
                            uint64_t ram_floor, const KvExtSnapshotPhase& phase, SessionError& kind,
                            std::string& error);
bool kv_ext_snapshot_rollback(const std::optional<SavedConversation>& backup, SessionState& ss,
                              const ModelGeometry& g, const QsaState* draft, void* stream,
                              const KvExtSnapshotPhase& phase, std::string& error);

} // namespace strata::core
