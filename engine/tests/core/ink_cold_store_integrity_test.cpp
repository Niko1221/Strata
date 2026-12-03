// Regression test for InkColdStore read integrity (PR 1 / Unit 1):
//   (a) Complete 8192B expert succeeds and matches expected payload.
//   (b) Truncated 4096B expert FAILS cleanly with structured InkColdReadError metadata
//       (expert_id, source, expected_bytes, actual_bytes, os_error, short_read=true)
//       instead of zero-filling and returning success.
//   (c) Legal tail alignment padding (5000B payload in 5000B file, aligned up to 8192B read)
//       still succeeds with exact payload bytes and zeroed tail padding.
#include "ink_cold_store.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static bool write_bytes(const fs::path& p, const std::vector<uint8_t>& buf) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return static_cast<bool>(out);
}

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path root = fs::temp_directory_path() /
        ("strata-cold-integrity-test-" + std::to_string(nonce));
    fs::create_directories(root);
    const fs::path file = root / "expert.bin";

    int failures = 0;

    // (a) Complete 8192B expert succeeds.
    {
        const std::vector<uint8_t> expected(8192, 0x5a);
        if (!write_bytes(file, expected)) {
            std::fprintf(stderr, "FAIL: cannot write complete fixture\n");
            fs::remove_all(root);
            return 10;
        }
        ink2::InkColdStore reader;
        std::string err;
        std::vector<ink2::InkColdExpertDesc> descs{{0, 8192, 4096, 0, 0}};
        if (!reader.open(file.string(), std::move(descs), expected.size(), 65536, 1, err)) {
            std::fprintf(stderr, "FAIL: complete open failed: %s\n", err.c_str());
            fs::remove_all(root);
            return 11;
        }
        int slot = -1;
        const uint8_t* data = reader.demand_wait(0, 0, 1, slot);
        const bool ok = (data != nullptr) && (slot >= 0) &&
                        std::equal(expected.begin(), expected.end(), data) &&
                        (reader.short_reads() == 0) && (reader.read_errors() == 0);
        std::printf("case=complete direct=%d ok=%d slot=%d short_reads=%llu read_errors=%llu\n",
                    reader.is_direct(), ok ? 1 : 0, slot,
                    static_cast<unsigned long long>(reader.short_reads()),
                    static_cast<unsigned long long>(reader.read_errors()));
        if (!ok) ++failures;
        if (slot >= 0) reader.unpin_slot(slot);
        reader.close();
    }

    // (b) Truncated 4096B expert (declared 8192B) FAILS cleanly with structured metadata.
    {
        const std::vector<uint8_t> expected(8192, 0x5a);
        if (!write_bytes(file, expected)) {
            std::fprintf(stderr, "FAIL: cannot write truncated fixture\n");
            fs::remove_all(root);
            return 12;
        }
        ink2::InkColdStore reader;
        std::string err;
        std::vector<ink2::InkColdExpertDesc> descs{{0, 8192, 4096, 0, 0}};
        if (!reader.open(file.string(), std::move(descs), expected.size(), 65536, 1, err)) {
            std::fprintf(stderr, "FAIL: truncated open failed: %s\n", err.c_str());
            fs::remove_all(root);
            return 13;
        }
        fs::resize_file(file, 4096);
        int slot = -1;
        const uint8_t* data = reader.demand_wait(0, 0, 1, slot);
        const auto rec = reader.last_error();
        const bool rejected = (data == nullptr) && (slot == -1);
        const bool meta_ok = (rec.expert_id == 0) &&
                             (rec.source == file.string()) &&
                             (rec.expected_bytes == 4096 || rec.expected_bytes == 8192) &&
                             (rec.actual_bytes < rec.expected_bytes) &&
                             rec.short_read &&
                             (reader.short_reads() >= 1) &&
                             (reader.read_errors() >= 1);
        std::printf("case=truncated direct=%d rejected=%d meta_ok=%d expert_id=%d expected=%zu actual=%zu os_error=%lld short_read=%d\n",
                    reader.is_direct(), rejected ? 1 : 0, meta_ok ? 1 : 0,
                    rec.expert_id, rec.expected_bytes, rec.actual_bytes,
                    static_cast<long long>(rec.os_error), rec.short_read ? 1 : 0);
        if (!rejected || !meta_ok) ++failures;
        if (slot >= 0) reader.unpin_slot(slot);
        reader.close();
    }

    // (c) Legal tail alignment padding (5000B payload in 5000B file, 8192B sector-aligned read) succeeds.
    {
        const std::vector<uint8_t> expected(5000, 0x3c);
        if (!write_bytes(file, expected)) {
            std::fprintf(stderr, "FAIL: cannot write padded fixture\n");
            fs::remove_all(root);
            return 14;
        }
        ink2::InkColdStore reader;
        std::string err;
        std::vector<ink2::InkColdExpertDesc> descs{{0, 5000, 4096, 0, 0}};
        if (!reader.open(file.string(), std::move(descs), expected.size(), 65536, 1, err)) {
            std::fprintf(stderr, "FAIL: padded open failed: %s\n", err.c_str());
            fs::remove_all(root);
            return 15;
        }
        int slot = -1;
        const uint8_t* data = reader.demand_wait(0, 0, 1, slot);
        const bool payload_ok = (data != nullptr) && (slot >= 0) &&
                                std::equal(expected.begin(), expected.end(), data);
        const bool tail_zero = (data != nullptr) &&
                               std::all_of(data + 5000, data + 8192, [](uint8_t b) { return b == 0; });
        const bool ok = payload_ok && tail_zero && (reader.short_reads() == 0) && (reader.read_errors() == 0);
        std::printf("case=legal_tail_pad direct=%d ok=%d payload_ok=%d tail_zero=%d short_reads=%llu\n",
                    reader.is_direct(), ok ? 1 : 0, payload_ok ? 1 : 0, tail_zero ? 1 : 0,
                    static_cast<unsigned long long>(reader.short_reads()));
        if (!ok) ++failures;
        if (slot >= 0) reader.unpin_slot(slot);
        reader.close();
    }

    fs::remove_all(root);
    std::printf("ink_cold_store_integrity_test failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
