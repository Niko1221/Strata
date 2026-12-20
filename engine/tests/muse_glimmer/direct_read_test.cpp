// Windows-only. Test exact ranges without allocating a large model.
#include "direct_read.hpp"
#include <cstdio>
#include <filesystem>
#include <vector>

int main() {
    using namespace strata::muse_glimmer;
    const auto file = std::filesystem::temp_directory_path() /
        ("muse-direct-" + std::to_string(GetCurrentProcessId()) + ".bin");
    const auto path = file.string();
    std::vector<uint8_t> data((17u << 20) + 39);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<uint8_t>((i * 17 + i / 257 + i / 65536) % 251);
    FILE* out = fopen(path.c_str(), "wbx");
    if (!out) return 1;
    const size_t written = fwrite(data.data(), 1, data.size(), out);
    if (fclose(out) || written != data.size()) return 2;
    DirectRead reader;
    auto verify = [&](size_t offset, size_t length) {
        size_t pos = offset;
        reader.visit(path, offset, length, [&](const uint8_t* src, size_t size) {
            if (size == 0 || size > (4u << 20) || size > offset + length - pos ||
                !std::equal(src, src + size, data.data() + pos))
                throw std::runtime_error("Direct read byte mismatch");
            pos += size;
        });
        if (pos != offset + length) throw std::runtime_error("Incomplete read");
    };
    verify(0, data.size());
    verify(65535, 2);
    verify(65536, 65536);
    verify(17, data.size() - 17);
    verify(data.size() - 1, 1);
    verify(data.size(), 0);
    try {
        verify(data.size() - 1, 2);
        return 3;
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()) != "GGUF direct read exceeds file length") return 4;
    }
    if (!std::filesystem::remove(file)) return 5;
    puts("Muse direct read PASS");
}
