#pragma once
// engine/src/glimmer/glimmer_protocol.hpp - Serve line-protocol policy helpers

#include <cstddef>

namespace strata::glimmer {

// A single image may use the documented head fallback when the template has no placeholder,
// but any other count mismatch must fail before the first KV write.
inline const char* image_placeholder_error(size_t placeholders, size_t images) {
    if (placeholders == 0 && images > 1) return "multiple images need matching placeholders";
    if (placeholders > 0 && placeholders != images) return "image placeholder count does not match images";
    return nullptr;
}

} // namespace strata::glimmer
