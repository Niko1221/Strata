#pragma once

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace strata::prefill {

// Split stages can finish selections concurrently. Independent append handles
// can overwrite each other's buffered writes, so lock through the final flush.
inline bool append_qsa_dump(const char* path, const int32_t (&header)[4],
                            const std::vector<int32_t>& ids, const std::vector<int32_t>& steps,
                            std::string& err) {
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    std::FILE* file = std::fopen(path, "ab");
    if (!file) {
        err = "prefill: cannot open STRATA_QSA_DUMP for append";
        return false;
    }
    const bool written = std::fwrite(header, sizeof(header), 1, file) == 1 &&
                         std::fwrite(ids.data(), sizeof(int32_t), ids.size(), file) == ids.size() &&
                         (steps.empty() || std::fwrite(steps.data(), sizeof(int32_t), steps.size(), file) == steps.size());
    const int closed = std::fclose(file);
    if (!written || closed != 0) {
        err = "prefill: failed to write or close STRATA_QSA_DUMP";
        return false;
    }
    return true;
}

}  // namespace strata::prefill
