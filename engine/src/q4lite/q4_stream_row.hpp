// Which row of a forward's residual buffer is the last token of that forward.
//
// Q4Engine::streams_dev() is row 0 of [nrows][hc*D]. Q4Engine::last_streams(out, k) copies the first k rows from that
// same address. After a one-token forward, row 0 is the only row. After a prefill chunk of several tokens, row 0 is
// the first token of the chunk and the last token of the prompt is row nrows-1. Copying one row from the start of
// the buffer returns a vector of the right length for the wrong token.
#pragma once

#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace strata::q4lite {

inline int last_prompt_row(int nrows) { return nrows - 1; }

inline std::size_t stream_row_offset(int row, std::size_t width) {
    return static_cast<std::size_t>(row) * width;
}

// Host copy used by the row test. The device copy in Q4Engine::copy_residual_row uses stream_row_offset the same way.
inline bool copy_host_stream_row(const float* base, int nrows, int row, std::size_t width, std::vector<float>& out, std::string& err) {
    if (!base || width == 0 || row < 0 || row >= nrows) {
        err = "stream row out of range";
        return false;
    }
    out.resize(width);
    std::memcpy(out.data(), base + stream_row_offset(row, width), width * sizeof(float));
    return true;
}

}  // namespace strata::q4lite
