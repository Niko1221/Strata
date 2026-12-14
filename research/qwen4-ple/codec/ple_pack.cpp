// Offline BF16 PLE packer. The selected 128-word rows must end exactly at EOF.
// hist INPUT OFFSET_BYTES ROWS HIST_OUT
// pack INPUT OFFSET_BYTES ROWS LENGTHS_IN PAYLOAD_OUT OFFSETS_OUT
// All multi-byte on-disk values are little endian except the MSB-first bitstream.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#endif

namespace {
namespace fs = std::filesystem;
using Byte = std::uint8_t;
using U64 = std::uint64_t;
constexpr std::size_t row_bytes = 256;
constexpr std::size_t batch = 4096;

U64 number(const std::string& text) {
    U64 value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::runtime_error("Expected an unsigned decimal offset or row count");
    return value;
}

void put64(Byte* dst, U64 value) {
    for (unsigned i = 0; i < 8; ++i) dst[i] = Byte(value >> (8 * i));
}

// Exclusive creation also protects aliases of an existing input or output.
// Delete only files we created if either output cannot be completed.
struct Output {
    fs::path path;
    std::FILE* file = nullptr;
    bool keep = false;
    explicit Output(const fs::path& name) : path(name) {
#ifdef _WIN32
        int fd = -1;
        if (_wsopen_s(&fd, path.c_str(), _O_WRONLY | _O_BINARY | _O_CREAT | _O_EXCL,
                      _SH_DENYRW, _S_IREAD | _S_IWRITE) == 0) {
            file = _wfdopen(fd, L"wb");
            if (!file) {
                _close(fd);
                std::error_code ec;
                fs::remove(path, ec);
            }
        }
#else
        file = std::fopen(path.c_str(), "wbx");
#endif
        if (!file) throw std::runtime_error("Cannot create a new output file. Existing paths are refused");
    }
    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;
    void write(const Byte* bytes, std::size_t size) {
        if (std::fwrite(bytes, 1, size, file) != size)
            throw std::runtime_error("Output write failed");
    }
    void finish() {
        auto* f = file;
        file = nullptr;
        if (std::fclose(f) != 0) throw std::runtime_error("Output flush failed");
    }
    ~Output() {
        if (file) std::fclose(file);
        if (!keep) {
            std::error_code ec;
            fs::remove(path, ec);
        }
    }
};

template<class Consumer>
void stream_rows(std::ifstream& input, U64 rows, Consumer consume) {
    std::vector<Byte> buffer(batch * row_bytes);
    while (rows) {
        const auto n = std::size_t(std::min<U64>(rows, batch));
        if (!input.read(reinterpret_cast<char*>(buffer.data()), std::streamsize(n * row_bytes)))
            throw std::runtime_error("Short input read");
        consume(buffer.data(), n);
        rows -= n;
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad())
        throw std::runtime_error("Input length changed during conversion");
}

inline unsigned exponent(const Byte* p) {
    return (p[0] >> 7) | ((p[1] & 127u) << 1);
}

void histogram(std::ifstream& input, U64 rows, const fs::path& path) {
    Output out(path);
    std::array<U64, 256> counts{};
    stream_rows(input, rows, [&](const Byte* src, std::size_t n) {
        for (std::size_t i = 0; i < n * row_bytes; i += 2) ++counts[exponent(src + i)];
    });
    std::array<Byte, 2048> bytes{};
    for (unsigned i = 0; i < 256; ++i) put64(bytes.data() + i * 8, counts[i]);
    out.write(bytes.data(), bytes.size());
    out.finish();
    out.keep = true;
}

struct Entry { unsigned code, reverse, width; };
using Book = std::array<Entry, 256>;

Book load_book(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::array<Byte, 256> widths{};
    if (!in.read(reinterpret_cast<char*>(widths.data()), 256) ||
        in.peek() != std::char_traits<char>::eof() || in.bad())
        throw std::runtime_error("LENGTHS_IN must contain exactly 256 bytes");
    for (Byte w : widths)
        if (w > 11) throw std::runtime_error("Invalid code width above 11");
    Book book{};
    unsigned next = 0;
    for (unsigned w = 1; w <= 11; ++w) {
        next <<= 1;
        for (unsigned s = 0; s < 256; ++s) {
            if (widths[s] != w) continue;
            if (next >= (1u << w)) throw std::runtime_error("Oversubscribed canonical lengths");
            unsigned reversed = 0;
            for (unsigned b = 0; b < w; ++b) reversed = (reversed << 1) | ((next >> b) & 1u);
            book[s] = {next, reversed, w};
            ++next;
        }
    }
    return book;
}

// A return of 256 asks the caller to copy the untouched input as a raw escape.
unsigned encode(const Byte* src, const Book& book, Byte* dst) {
    unsigned acc = 0, pending = 0, size = 136;
    for (unsigned group = 0; group < 4; ++group) {
        const bool reverse = (group & 1u) != 0;
        unsigned count = 0;
        // Reversing the symbol order AND each code reverses the entire group.
        for (unsigned j = 0; j < 32; ++j) {
            const unsigned i = 32 * group + (reverse ? 31 - j : j);
            const Byte* p = src + 2 * i;
            const Entry& e = book[exponent(p)];
            if (!e.width) return 256;
            dst[i] = Byte((p[0] & 127u) | (p[1] & 128u));
            acc = (acc << e.width) | (reverse ? e.reverse : e.code);
            count += e.width;
            pending += e.width;
            while (pending >= 8) {
                pending -= 8;
                if (size >= 255) return 256;
                dst[size++] = Byte(acc >> pending);
            }
        }
        dst[128 + 2 * group] = Byte(count);
        dst[129 + 2 * group] = Byte(count >> 8);
    }
    // Keep pending bits across group boundaries. Only the final byte is padded.
    if (pending) {
        if (size >= 255) return 256;
        dst[size++] = Byte(acc << (8 - pending));
    }
    return size;
}

void pack(std::ifstream& input, U64 rows, const Book& book,
          const fs::path& data_path, const fs::path& offsets_path) {
    Output data(data_path), offsets(offsets_path);
    std::vector<Byte> encoded(batch * row_bytes), positions(batch * 8);
    U64 total = 0, escapes = 0;
    put64(positions.data(), 0);
    offsets.write(positions.data(), 8);
    stream_rows(input, rows, [&](const Byte* src, std::size_t n) {
        std::size_t pos = 0;
        for (std::size_t r = 0; r < n; ++r) {
            const Byte* row = src + r * row_bytes;
            Byte* dst = encoded.data() + pos;
            const unsigned size = encode(row, book, dst);
            if (size == row_bytes) {
                std::memcpy(dst, row, row_bytes);
                ++escapes;
            }
            pos += size;
            total += size;
            put64(positions.data() + 8 * r, total);
        }
        data.write(encoded.data(), pos);
        offsets.write(positions.data(), 8 * n);
    });
    data.finish();
    offsets.finish();
    data.keep = offsets.keep = true;
    std::printf("payload_bytes=%llu raw_rows=%llu\n",
                static_cast<unsigned long long>(total), static_cast<unsigned long long>(escapes));
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        const std::string mode = argc > 1 ? fs::path(argv[1]).string() : "";
        if (!((mode == "hist" && argc == 6) || (mode == "pack" && argc == 8))) {
            std::fputs("ple_pack hist INPUT OFFSET_BYTES ROWS HIST_OUT\n"
                       "ple_pack pack INPUT OFFSET_BYTES ROWS LENGTHS_IN PAYLOAD_OUT OFFSETS_OUT\n", stderr);
            return 2;
        }
        const U64 offset = number(fs::path(argv[3]).string());
        const U64 rows = number(fs::path(argv[4]).string());
        constexpr auto limit = U64(std::numeric_limits<std::streamoff>::max());
        if (offset > limit || rows > (limit - offset) / row_bytes)
            throw std::runtime_error("Input byte range overflows");
        std::ifstream input(fs::path(argv[2]), std::ios::binary | std::ios::ate);
        if (!input || std::streamoff(input.tellg()) != std::streamoff(offset + rows * row_bytes))
            throw std::runtime_error("Expected file size OFFSET_BYTES + ROWS * 256");
        if (!input.seekg(std::streamoff(offset), std::ios::beg))
            throw std::runtime_error("Input seek failed");
        if (mode == "hist") histogram(input, rows, argv[5]);
        else pack(input, rows, load_book(argv[5]), argv[6], argv[7]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ple_pack error: %s\n", e.what());
        return 1;
    }
}
