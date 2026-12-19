// src/core/bgenb_framing_test.cpp - targeted unit tests for BGENB binary token IPC framing.
#include "strata/core/bgenb_framing.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void append_le_i32(std::string& wire, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    wire.push_back(static_cast<char>(u & 0xffu));
    wire.push_back(static_cast<char>((u >> 8) & 0xffu));
    wire.push_back(static_cast<char>((u >> 16) & 0xffu));
    wire.push_back(static_cast<char>((u >> 24) & 0xffu));
}

void append_bgenb(std::string& wire, const std::string& header, const std::vector<int32_t>& ids) {
    wire.append(header);
    wire.push_back('\n');
    for (int32_t id : ids) append_le_i32(wire, id);
}

}  // namespace

int main() {
    using namespace strata::core;

    // 1. Header count parser edge cases.
    {
        int64_t cnt = 0, raw = 0;
        std::string err;
        check(parse_bgenb_count("BGENB 0 128 temperature=0.6 slot_read=1 n=193000", 262144, cnt, err, &raw) &&
              cnt == 193000 && raw == 193000 && err.empty(),
              "valid BGENB header with sampling keys and n=193000");
        check(parse_bgenb_count("BGENB 3 1 n=1", 262144, cnt, err, &raw) && cnt == 1,
              "valid minimal BGENB header n=1");
        check(parse_bgenb_count("BGENB 0 64 n=262144 pen_from=12", 262144, cnt, err, &raw) && cnt == 262144,
              "valid BGENB header with n=max_context in middle of keys");

        check(!parse_bgenb_count("BGEN 0 64 1,2,3", 262144, cnt, err, &raw),
              "reject non-BGENB prefix");
        check(!parse_bgenb_count("BGENB 0 64 temperature=0.5", 262144, cnt, err, &raw) && raw == 0,
              "reject missing n= key");
        check(!parse_bgenb_count("BGENB 0 64 n=0", 262144, cnt, err, &raw) && raw == 0,
              "reject n=0");
        check(!parse_bgenb_count("BGENB 0 64 n=-5", 262144, cnt, err, &raw) && raw == 0,
              "reject negative n=");
        check(!parse_bgenb_count("BGENB 0 64 n=12abc", 262144, cnt, err, &raw) && raw == 0,
              "reject non-numeric n=");
        check(!parse_bgenb_count("BGENB 0 64 n=", 262144, cnt, err, &raw) && raw == 0,
              "reject empty n=");
        check(!parse_bgenb_count("BGENB 0 64 n=10 n=10", 262144, cnt, err, &raw) && raw == 0,
              "reject duplicate n=");
        check(!parse_bgenb_count("BGENB 0 64 n=262145", 262144, cnt, err, &raw) && raw == 262145,
              "reject n > max_context while surfacing raw count for bounded pipe drain");
        check(!parse_bgenb_count("BGENB 0 64 n=99999999999999999999999", 262144, cnt, err, &raw) && raw == 0,
              "reject uint64/int64 overflow n=");
    }

    // 2. Mixed stream with embedded 0x0A ('\n') bytes inside token IDs, CRLF headers, short reads (1B, 7B, 64KB),
    //    EINTR injection, and bounded drain of an oversized BGENB frame followed by valid commands!
    {
        std::vector<int32_t> ids_a = {10, 266, 0x0a0a0a0a, 151644, 0, 2147483647, 13, 2573};
        std::vector<int32_t> ids_oversize(512, 42);
        std::vector<int32_t> ids_b = {1, 2, 10, 10, 10, 99999};

        std::string wire;
        wire += "BSTOP 2\n";
        append_bgenb(wire, "BGENB 0 256 temperature=0.6 slot_read=1 n=" + std::to_string(ids_a.size()) + "\r", ids_a);
        wire += "BYIELD 0\r\n";
        append_bgenb(wire, "BGENB 1 128 n=" + std::to_string(ids_oversize.size()), ids_oversize);  // exceeds max=256 -> drained
        append_bgenb(wire, "BGENB 3 64 n=" + std::to_string(ids_b.size()), ids_b);
        wire += "QUIT\n";

        for (size_t max_chunk : {size_t(1), size_t(7), size_t(64), size_t(65536)}) {
            size_t pos = 0;
            size_t calls = 0;
            auto mock_read = [&](char* dst, size_t cap) -> ptrdiff_t {
                ++calls;
                // Inject EINTR every 5th call to exercise retry loop in both getline and read_exact/discard_exact.
                if (calls % 5 == 0) {
                    errno = EINTR;
                    return -1;
                }
                if (pos >= wire.size()) return 0;
                const size_t n = std::min({cap, max_chunk, wire.size() - pos});
                std::memcpy(dst, wire.data() + pos, n);
                pos += n;
                return static_cast<ptrdiff_t>(n);
            };

            BgenbStreamReader reader(mock_read);
            BgenbFrame f;

            check(reader.read_next(f, 256) && !f.has_bin && f.line == "BSTOP 2",
                  "short-read mixed stream: BSTOP 2");
            check(reader.read_next(f, 256) && f.has_bin && f.bin_ok &&
                  f.line == "BGENB 0 256 temperature=0.6 slot_read=1 n=8" && f.bin_ids == ids_a,
                  "short-read mixed stream: BGENB with 0x0A token bytes & CRLF header exact");
            check(reader.read_next(f, 256) && !f.has_bin && f.line == "BYIELD 0",
                  "short-read mixed stream: BYIELD 0 right after binary payload");
            check(reader.read_next(f, 256) && f.has_bin && !f.bin_ok && f.bin_ids.empty() &&
                  f.bin_error.find("exceeds context") != std::string::npos,
                  "short-read mixed stream: oversized BGENB rejected and drained cleanly");
            check(reader.read_next(f, 256) && f.has_bin && f.bin_ok && f.bin_ids == ids_b,
                  "short-read mixed stream: pipe stays 100% synchronized after oversized drain");
            check(reader.read_next(f, 256) && !f.has_bin && f.line == "QUIT",
                  "short-read mixed stream: QUIT exact");
            check(!reader.read_next(f, 256), "short-read mixed stream: clean EOF");
        }
    }

    // 3. Mid-payload EOF must abort cleanly (never emit partial/truncated BGENB).
    {
        std::string trunc = "BGENB 0 128 n=100\n";
        trunc.append(120, '\x01');  // only 30 tokens instead of 100
        size_t pos = 0;
        BgenbStreamReader reader([&](char* dst, size_t cap) -> ptrdiff_t {
            if (pos >= trunc.size()) return 0;
            const size_t n = std::min<size_t>({cap, size_t(17), trunc.size() - pos});
            std::memcpy(dst, trunc.data() + pos, n);
            pos += n;
            return static_cast<ptrdiff_t>(n);
        });
        BgenbFrame f;
        check(!reader.read_next(f, 262144), "mid-payload EOF returns false (no partial BGENB emitted)");
    }

    // 4. Negative token ID rejection in decode_bgenb_ids (matches parse_i64_list [0, INT32_MAX]).
    {
        std::vector<int64_t> out;
        std::string err;
        check(decode_bgenb_ids({0, 10, 2147483647}, out, err) && out.size() == 3 &&
              out[0] == 0 && out[1] == 10 && out[2] == 2147483647,
              "decode_bgenb_ids accepts [0, INT32_MAX]");
        check(!decode_bgenb_ids({1, -1, 2}, out, err) && out.empty() && !err.empty(),
              "decode_bgenb_ids rejects negative token ID");
        check(!decode_bgenb_ids({}, out, err) && !err.empty(),
              "decode_bgenb_ids rejects empty token list");
    }

#if !defined(_WIN32)
    // 5. Real POSIX pipe(2) stress test with realistic 193,000-token (772 KiB) payload + follow-up command!
    {
        constexpr size_t kLargeN = 193000;
        std::vector<int32_t> large_ids(kLargeN);
        for (size_t i = 0; i < kLargeN; ++i) {
            // Mix realistic vocab IDs including frequent 0x0A bytes.
            large_ids[i] = static_cast<int32_t>((i * 2654435761u) % 248320u);
            if ((i & 31u) == 0) large_ids[i] = 10;
        }
        std::string wire;
        wire.reserve(kLargeN * 4 + 128);
        append_bgenb(wire, "BGENB 7 4096 temperature=0.7 top_p=0.95 n=" + std::to_string(kLargeN), large_ids);
        wire += "BSTOP 7\n";

        int fds[2] = {-1, -1};
        check(::pipe(fds) == 0, "POSIX pipe(2) created");
        if (fds[0] >= 0 && fds[1] >= 0) {
            std::thread writer([&] {
                size_t off = 0;
                while (off < wire.size()) {
                    const size_t chunk = std::min<size_t>(4093, wire.size() - off);  // odd chunk size across pipe buffer
                    const ssize_t w = ::write(fds[1], wire.data() + off, chunk);
                    if (w < 0 && errno == EINTR) continue;
                    if (w <= 0) break;
                    off += static_cast<size_t>(w);
                }
                ::close(fds[1]);
            });

            const auto t0 = std::chrono::steady_clock::now();
            BgenbStreamReader reader([&](char* dst, size_t cap) -> ptrdiff_t {
                return read_fd_raw(fds[0], dst, cap);
            });
            BgenbFrame f1, f2, f3;
            const bool ok1 = reader.read_next(f1, 262144);
            const auto t1 = std::chrono::steady_clock::now();
            const bool ok2 = reader.read_next(f2, 262144);
            const bool ok3 = reader.read_next(f3, 262144);
            writer.join();
            ::close(fds[0]);

            std::vector<int64_t> decoded;
            std::string derr;
            const bool dok = ok1 && f1.bin_ok && decode_bgenb_ids(f1.bin_ids, decoded, derr);
            const auto t2 = std::chrono::steady_clock::now();
            const double read_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double total_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
            check(ok1 && f1.has_bin && f1.bin_ok && f1.bin_ids == large_ids,
                  "POSIX pipe 193K-token (772 KiB) BGENB frame bit-exact");
            check(dok && decoded.size() == kLargeN && decoded[0] == 10 && decoded[kLargeN - 1] == large_ids.back(),
                  "POSIX pipe 193K-token decode_bgenb_ids exact");
            check(ok2 && !f2.has_bin && f2.line == "BSTOP 7",
                  "POSIX pipe follow-up BSTOP 7 after 193K BGENB frame exact");
            check(!ok3, "POSIX pipe clean EOF");
            std::printf("  193K-token BGENB POSIX pipe: read=%.2f ms, total_decode=%.2f ms\n", read_ms, total_ms);
        }
    }
#endif

    std::printf("bgenb_framing_test: %d checks, %d failures -> %s\n",
                g_checks, g_fails, g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}
