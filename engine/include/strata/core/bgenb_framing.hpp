// include/strata/core/bgenb_framing.hpp - zero-copy binary BGENB stdin framing reader.
//
// Wire format (written by serve/server.py when STRATA_BGENB=1 and engine INFO advertises bgenb=1):
//   Text header line:  "BGENB <slot> <max_new>[ key=val...] n=<count>\n"
//   Binary payload:    exact <count> * 4 bytes of little-endian int32_t token IDs
//
// Framing runs inside the dedicated stdin reader thread (strata-stdin) so read-ahead bytes
// buffered by read(2) past the header's '\n' (including 0x0A bytes inside token IDs) are
// consumed atomically before scanning the next text line. Pipe desynchronization is impossible
// even when downstream slot validation rejects the BGENB command.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace strata::core {

/// Hard upper cap for draining oversized BGENB payloads (> max_tokens) to keep the pipe
/// synchronized without risking OOM or multi-gigabyte hangs on malformed headers (4M tokens = 16 MiB).
inline constexpr int64_t kBgenbMaxDiscardTokens = int64_t{4} << 20;

/// One framed message popped from the stdin reader queue.
struct BgenbFrame {
    std::string line;
    std::vector<int32_t> bin_ids;
    bool has_bin = false;   ///< true iff line started with "BGENB "
    bool bin_ok = true;     ///< false iff header count validation failed (non-EOF error)
    std::string bin_error;
};

namespace bgenb_detail {

inline bool is_little_endian_host() noexcept {
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && defined(__ORDER_BIG_ENDIAN__)
    return __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__;
#elif defined(_WIN32) || defined(__x86_64__) || defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
    return true;
#else
    const uint16_t v = 1;
    uint8_t b[2] = {};
    std::memcpy(b, &v, 2);
    return b[0] == 1;
#endif
}

inline int32_t read_le_i32(const uint8_t* p) noexcept {
    const uint32_t u = static_cast<uint32_t>(p[0]) |
                       (static_cast<uint32_t>(p[1]) << 8) |
                       (static_cast<uint32_t>(p[2]) << 16) |
                       (static_cast<uint32_t>(p[3]) << 24);
    int32_t out = 0;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline void byteswap_i32_inplace(int32_t* p, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        uint8_t b[4] = {};
        std::memcpy(b, p + i, 4);
        p[i] = read_le_i32(b);
    }
}

}  // namespace bgenb_detail

/// Parse `n=<count>` from a "BGENB <slot> <max_new>... n=<count>" header line.
/// On success (0 < count <= max_tokens): returns true and sets `out_count` and `parsed_raw_count`.
/// On failure: returns false, sets `err`, and sets `parsed_raw_count` (> 0 only when `n=` parsed as a
/// clean positive decimal integer that exceeded `max_tokens`, allowing bounded pipe drain).
inline bool parse_bgenb_count(const std::string& line, int64_t max_tokens,
                              int64_t& out_count, std::string& err,
                              int64_t* parsed_raw_count = nullptr) {
    out_count = 0;
    if (parsed_raw_count) *parsed_raw_count = 0;
    err.clear();
    if (line.rfind("BGENB ", 0) != 0) {
        err = "BGENB: missing command prefix";
        return false;
    }

    size_t pos = 6;
    const size_t len = line.size();
    int tok_idx = 0;
    bool found = false;
    int64_t val = 0;

    while (pos < len) {
        while (pos < len && line[pos] == ' ') ++pos;
        if (pos >= len) break;
        const size_t start = pos;
        while (pos < len && line[pos] != ' ') ++pos;
        const size_t tlen = pos - start;
        ++tok_idx;
        // Skip <slot> (tok 1) and <max_new> (tok 2); parse n=<digits> among key=val tokens.
        if (tok_idx <= 2) continue;
        if (tlen >= 2 && line[start] == 'n' && line[start + 1] == '=') {
            if (found) {
                err = "BGENB: duplicate n= count";
                return false;
            }
            if (tlen == 2) {
                err = "BGENB: empty n= count";
                return false;
            }
            uint64_t acc = 0;
            constexpr uint64_t kCap = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            for (size_t i = start + 2; i < pos; ++i) {
                const unsigned char ch = static_cast<unsigned char>(line[i]);
                if (ch < '0' || ch > '9') {
                    err = "BGENB: invalid n= count";
                    return false;
                }
                const uint64_t digit = static_cast<uint64_t>(ch - '0');
                if (acc > (kCap - digit) / 10) {
                    err = "BGENB: n= count overflow";
                    return false;
                }
                acc = acc * 10 + digit;
            }
            val = static_cast<int64_t>(acc);
            found = true;
        }
    }

    if (!found) {
        err = "BGENB: missing n=<count> key";
        return false;
    }
    if (val <= 0) {
        err = "BGENB: n= count must be positive";
        return false;
    }
    if (parsed_raw_count) *parsed_raw_count = val;
    if (max_tokens <= 0 || val > max_tokens ||
        static_cast<uint64_t>(val) > std::numeric_limits<size_t>::max() / 4) {
        err = "BGENB: token count (" + std::to_string(val) + ") exceeds context (" +
              std::to_string(std::max<int64_t>(0, max_tokens)) + ")";
        return false;
    }
    out_count = val;
    return true;
}

/// Convert validated int32 binary payload to int64 token IDs (rejecting negative IDs, matching parse_i64_list).
inline bool decode_bgenb_ids(const std::vector<int32_t>& bin_ids, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (bin_ids.empty()) {
        err = "token list was empty";
        return false;
    }
    out.resize(bin_ids.size());
    for (size_t i = 0; i < bin_ids.size(); ++i) {
        const int32_t id = bin_ids[i];
        if (id < 0) {
            out.clear();
            err = "invalid token id: expected an integer in [0, 2147483647]";
            return false;
        }
        out[i] = static_cast<int64_t>(id);
    }
    return true;
}

/// Buffered reader wrapping a raw read function (POSIX read(2) / Win32 _read / test mock) that
/// transparently decodes both newline-delimited text commands and binary-framed `BGENB` commands.
template <class ReadFn>
class BgenbStreamReader {
public:
    explicit BgenbStreamReader(ReadFn read_fn) : read_fn_(std::move(read_fn)) {}

    /// Read the next framed command (text line or BGENB header + exact little-endian int32 payload).
    /// Returns false on clean EOF or mid-payload truncation/read error.
    bool read_next(BgenbFrame& out, int64_t max_tokens) {
        out = {};
        std::string line;
        if (!getline_buffered(line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();

        if (line.rfind("BGENB ", 0) != 0) {
            out.line = std::move(line);
            out.has_bin = false;
            out.bin_ok = true;
            return true;
        }

        out.has_bin = true;
        int64_t count = 0;
        int64_t raw_count = 0;
        std::string perr;
        if (!parse_bgenb_count(line, max_tokens, count, perr, &raw_count)) {
            if (raw_count > max_tokens && raw_count <= kBgenbMaxDiscardTokens) {
                if (!discard_exact(static_cast<size_t>(raw_count) * 4)) return false;
            }
            out.line = std::move(line);
            out.bin_ok = false;
            out.bin_error = std::move(perr);
            return true;
        }

        const size_t n_tok = static_cast<size_t>(count);
        out.bin_ids.resize(n_tok);
        if (!read_exact(reinterpret_cast<char*>(out.bin_ids.data()), n_tok * 4)) {
            out = {};
            return false;
        }
        if (!bgenb_detail::is_little_endian_host()) {
            bgenb_detail::byteswap_i32_inplace(out.bin_ids.data(), n_tok);
        }
        out.line = std::move(line);
        out.bin_ok = true;
        return true;
    }

private:
    bool getline_buffered(std::string& out) {
        char chunk[65536];
        for (;;) {
            const size_t nlpos = buf_.find('\n', scanned_);
            if (nlpos != std::string::npos) {
                out.assign(buf_, 0, nlpos);
                buf_.erase(0, nlpos + 1);
                scanned_ = 0;
                return true;
            }
            scanned_ = buf_.size();
            const ptrdiff_t n = read_fn_(chunk, sizeof chunk);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) {
                if (buf_.empty()) return false;
                out.swap(buf_);
                buf_.clear();
                scanned_ = 0;
                return true;
            }
            buf_.append(chunk, static_cast<size_t>(n));
        }
    }

    bool read_exact(char* dst, size_t total_bytes) {
        size_t got = 0;
        if (!buf_.empty()) {
            const size_t take = std::min(buf_.size(), total_bytes);
            std::memcpy(dst, buf_.data(), take);
            buf_.erase(0, take);
            scanned_ = 0;
            got += take;
        }
        while (got < total_bytes) {
            const ptrdiff_t n = read_fn_(dst + got, total_bytes - got);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;  // unexpected EOF mid-payload
            got += static_cast<size_t>(n);
        }
        return true;
    }

    bool discard_exact(size_t total_bytes) {
        size_t dropped = 0;
        if (!buf_.empty()) {
            const size_t take = std::min(buf_.size(), total_bytes);
            buf_.erase(0, take);
            scanned_ = 0;
            dropped += take;
        }
        char scratch[65536];
        while (dropped < total_bytes) {
            const size_t want = std::min(sizeof scratch, total_bytes - dropped);
            const ptrdiff_t n = read_fn_(scratch, want);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            dropped += static_cast<size_t>(n);
        }
        return true;
    }

    ReadFn read_fn_;
    std::string buf_;
    size_t scanned_ = 0;
};

inline void ensure_fd_binary(int fd) noexcept {
#if defined(_WIN32)
    (void) _setmode(fd, _O_BINARY);
#else
    (void) fd;
#endif
}

inline ptrdiff_t read_fd_raw(int fd, char* dst, size_t max_bytes) noexcept {
#if defined(_WIN32)
    const unsigned chunk = static_cast<unsigned>(std::min<size_t>(max_bytes, 1u << 30));
    return static_cast<ptrdiff_t>(_read(fd, dst, chunk));
#else
    return static_cast<ptrdiff_t>(::read(fd, dst, max_bytes));
#endif
}

}  // namespace strata::core
