#pragma once

#include "strata/artifact/sha256.hpp"

#include <cerrno>
#include <fcntl.h>
#include <memory>
#include <new>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace strata::kernels::cpu::gfx1201_exp {

constexpr size_t table_bytes = 20972920;
constexpr std::array<uint8_t, 32> table_digest = {
    0x5b, 0x63, 0xed, 0x45, 0x9b, 0xf4, 0x9d, 0x33, 0x3e, 0xa9, 0xc6, 0xdb, 0x82, 0x6f, 0x3e, 0x61,
    0xa1, 0x39, 0x7e, 0x2e, 0xd6, 0x64, 0x01, 0x60, 0x81, 0xa9, 0x21, 0xaa, 0x25, 0xce, 0x8a, 0xed};

inline bool supported_arch(std::string_view name) {
    return name.substr(0, name.find(':')) == "gfx1201";
}

inline std::unique_ptr<uint32_t[]> load_table(const char* path) {
    if (!path || !*path)
        return nullptr;
    const int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (fd < 0)
        return nullptr;
    struct CloseFile {
        int fd;
        ~CloseFile() { close(fd); }
    } file{fd};
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != table_bytes)
        return nullptr;
    std::unique_ptr<uint32_t[]> words(new (std::nothrow) uint32_t[table_bytes / 4]);
    if (!words)
        return nullptr;
    // Keep a private snapshot: replacing or truncating the source file later
    // cannot invalidate the digest or the bounds of the lookup indices.
    auto* bytes = reinterpret_cast<uint8_t*>(words.get());
    for (size_t used = 0; used < table_bytes;) {
        const auto n = read(fd, bytes + used, table_bytes - used);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return nullptr;
        used += static_cast<size_t>(n);
    }
    artifact::Sha256 hash;
    hash.update(bytes, table_bytes);
    if (hash.finish() != table_digest)
        return nullptr;
    return words;
}

} // namespace strata::kernels::cpu::gfx1201_exp
