// The session streaming staging's implementation — device-free; the engine binds the CUDA
// hooks (conversation_snapshot.cpp's cudaMallocHost pair) and the join handles at its own
// startup, the CPU tests bind aligned_alloc/free and counters.
#include "strata/core/session_stream.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

namespace {

// Case-insensitive equality over ASCII (no locale, no <cstring> variant surprises).
bool ieq(const char* v, const char* word) {
    while (*v != '\0' && *word != '\0') {
        char a = *v, b = *word;
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
        ++v;
        ++word;
    }
    return *v == '\0' && *word == '\0';
}

} // namespace

SessionStreamConfig session_stream_config_from_env() {
    SessionStreamConfig c;
    const char* v = std::getenv("STRATA_SESSION_STREAM");
    if (v == nullptr || *v == '\0') return c;                       // unset: the default (on)
    if (ieq(v, "0") || ieq(v, "off")) { c.enabled = false; return c; }
    if (ieq(v, "1") || ieq(v, "on")) return c;                      // explicit on: the default
    std::fprintf(stderr,
                 "strata serve: STRATA_SESSION_STREAM=\"%s\" is not a knob value (0/off or 1/on); "
                 "keeping the default (streaming on)\n", v);
    return c;
}

bool SessionStreamStaging::allocate(uint64_t piece_bytes, int pieces, const SessionStreamHooks& hooks,
                                    std::string& error) {
    release();
    error.clear();
    if (piece_bytes == 0 || pieces < 1 || pieces > 2) {
        error = "session-stream: bad staging geometry (pieces 1-2, non-zero piece size)";
        return false;
    }
    if (!hooks.alloc || !hooks.dealloc) {
        error = "session-stream: the staging needs an allocator";
        return false;
    }
    hooks_ = hooks;
    for (int i = 0; i < pieces; ++i) {
        void* p = nullptr;
        if (!hooks_.alloc(&p, piece_bytes)) {
            // the pieces already taken go back; a failed ring holds nothing (re-allocatable)
            for (int j = 0; j < i; ++j) {
                if (host_[j] != nullptr) hooks_.dealloc(host_[j]);
                host_[j] = nullptr;
                busy_[j] = false;
            }
            pieces_ = 0;
            piece_bytes_ = 0;
            error = "session-stream: staging allocation failed at piece " + std::to_string(i);
            return false;
        }
        host_[i] = p;
        busy_[i] = false;
    }
    piece_bytes_ = piece_bytes;
    pieces_ = pieces;
    return true;
}

void SessionStreamStaging::join_async() {
    if (hooks_.join_park != nullptr) hooks_.join_park();
    if (hooks_.join_ckpt != nullptr) hooks_.join_ckpt();
}

uint8_t* SessionStreamStaging::buffer(int i) const {
    if (i < 0 || i >= pieces_ || busy_[i]) return nullptr;   // a marked piece is never handed out
    return static_cast<uint8_t*>(host_[i]);
}

void SessionStreamStaging::mark(int i, bool b) {
    if (i >= 0 && i < pieces_) busy_[i] = b;
}

void SessionStreamStaging::release() {
    for (int i = 0; i < pieces_ && i < 2; ++i) {
        if (host_[i] != nullptr && hooks_.dealloc != nullptr) hooks_.dealloc(host_[i]);
        host_[i] = nullptr;
        busy_[i] = false;
    }
    pieces_ = 0;
    piece_bytes_ = 0;
}

} // namespace strata::core