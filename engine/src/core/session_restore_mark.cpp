// The streaming restore's abort-to-watermark mark (spec 2026-12-18-session-streaming-design.md
// §2) — device-free host bookkeeping on the session carves, its own translation unit so the
// staging TU (and its CPU test) stay free of the shared-KV pool's link dependencies.
#include "strata/core/session_stream.hpp"

#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"

#include <limits>
#include <string>
#include <vector>

namespace strata::core {

SessionRestoreMark session_restore_mark_capture(const std::vector<SessionState*>& sessions) {
    SessionRestoreMark m;
    m.kv_first_dirty.reserve(sessions.size());
    for (const SessionState* s : sessions) {
        // the contract: every entry non-null (the handler's carves are).  A null here would be a
        // handler bug — the abort's validation is the guard that turns it into a refusal there.
        m.kv_first_dirty.push_back(s ? s->kv_first_dirty : std::numeric_limits<int64_t>::max());
        if (s && s->shared_kv) m.has_shared_kv = true;
    }
    return m;
}

bool session_restore_mark_abort(const SessionRestoreMark& mark, const std::vector<SessionState*>& sessions,
                                std::string& error) {
    if (mark.kv_first_dirty.size() != sessions.size()) {
        error = "session restore abort: the mark does not describe the carves";
        return false;
    }
    for (size_t i = 0; i < sessions.size(); ++i) {
        if (!sessions[i]) {
            error = "session restore abort: a carve is null";
            return false;
        }
        // direct assignment: a low-water mark only ever goes down by itself, so restoring it is
        // the one operation the watermark cannot do for itself
        sessions[i]->kv_first_dirty = mark.kv_first_dirty[i];
        if (mark.has_shared_kv && sessions[i]->shared_kv)
            shared_kv_truncate(*sessions[i], mark.shared_truncate_cells, nullptr);
    }
    return true;
}

} // namespace strata::core