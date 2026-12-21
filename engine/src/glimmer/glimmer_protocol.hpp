#pragma once

#include <cstddef>
#include <cstdio>

namespace strata::glimmer {

// Emit the full 16-field DONE record consumed by serve.server.StrataEngine._parse_done.
// A single image may use the documented head fallback when the template has no placeholder,
// but any other count mismatch must fail before the first KV write.
inline const char* image_placeholder_error(size_t placeholders, size_t images) {
    if (placeholders == 0 && images > 1) return "multiple images need matching placeholders";
    if (placeholders > 0 && placeholders != images) return "image placeholder count does not match images";
    return nullptr;
}

inline void emit_done16(long long produced, size_t prompt_n, double pp_ms, double dec_ms,
                        const char* finish, int drafts_acc, int drafts_off, int cached_n,
                        int fresh_n) {
    std::printf("DONE %lld %zu %.1f %.1f %s %d %d %d 0 0 0 0 0.0 %d 0\n",
                produced, prompt_n, pp_ms, dec_ms, finish,
                drafts_acc, drafts_off, cached_n, fresh_n);
}

} // namespace strata::glimmer
