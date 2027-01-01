#pragma once
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <filesystem>
#include <fstream>
#include <vector>

namespace strata::core {

// Persistent descriptor codec. The byte limit is reserved before any backend
// allocates checkpoint arrays. No native structs or device pointers on disk.
class SessionArchive {
    std::istream* input_;
    std::ostream* output_;
    size_t left_;
    uint64_t hash_ = 14695981039346656037ull;
public:
    SessionArchive(std::istream* in, std::ostream* out, size_t limit)
        : input_(in), output_(out), left_(limit) {}
    bool reading() const { return input_ != nullptr; }
    size_t left() const { return left_; }
    uint64_t checksum() const { return hash_; }
    void mix(const void* data, size_t bytes) {
        auto p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < bytes; ++i) hash_ = (hash_ ^ p[i]) * 1099511628211ull;
    }
    bool transfer(void* data, size_t bytes) {
        if (bytes > left_) return false;
        if (!bytes) return true;
        if (reading()) {
            if (!input_->read(static_cast<char*>(data), bytes)) return false;
        } else if (!output_->write(static_cast<const char*>(data), bytes)) return false;
        mix(data, bytes);
        left_ -= bytes;
        return true;
    }
    // A second, independently checked descriptor in the reserved padding.
    // Call on a copy taken before the primary codec, preserving its identity binding.
    static constexpr size_t recovery_footer = 16;
    template<class Codec>
    bool recovery(std::streampos end, Codec codec) {
        if (left_ < recovery_footer || end < std::streampos(left_)) return false;
        const auto footer = end - std::streamoff(recovery_footer);
        uint64_t bytes = 0, sum = 0;
        if (reading()) {
            input_->clear();
            input_->seekg(footer);
            if (!input_->read(reinterpret_cast<char*>(&bytes), 8) ||
                !input_->read(reinterpret_cast<char*>(&sum), 8) ||
                !bytes || bytes > left_ - recovery_footer) return false;
            input_->seekg(footer - std::streamoff(bytes));
            mix(&bytes, sizeof(bytes));
            left_ = bytes;
            return codec(*this) && checksum() == sum;
        }
        const auto start = output_->tellp();
        if (start < 0 || start >= footer) return false;
        bytes = uint64_t(footer - start); // includes padding up to the footer
        mix(&bytes, sizeof(bytes));
        left_ = size_t(bytes);
        if (!codec(*this)) return false;
        sum = checksum();
        output_->seekp(footer);
        return bool(output_->write(reinterpret_cast<const char*>(&bytes), 8)
                            .write(reinterpret_cast<const char*>(&sum), 8));
    }
    std::streampos end_position() const {
        return (reading() ? input_->tellg() : output_->tellp()) + std::streamoff(left_);
    }
    template<class T> bool number(T& value) {
        static_assert(std::is_integral_v<T> && (sizeof(T) == 4 || sizeof(T) == 8));
        return transfer(&value, sizeof(T));
    }
    template<class T> bool array(std::vector<T>& data, size_t count) {
        static_assert(std::is_integral_v<T>);
        if (count > left_ / sizeof(T)) return false;
        if (reading()) data.resize(count);
        return data.size() == count && transfer(data.data(), count * sizeof(T));
    }
};

// Include the same build version the engine reports via --version.
inline uint64_t session_version_key(uint64_t config, const char* version) {
    SessionArchive hash(nullptr, nullptr, 0);
    hash.mix(&config, sizeof(config));
    hash.mix(version, std::char_traits<char>::length(version));
    return hash.checksum();
}

// Qwen samples the first and last MiB of each input, in role order.
// Moving an unchanged file does not invalidate a conversation.
inline uint64_t session_file_key(const std::string& path, uint64_t seed) {
    if (!seed || path.empty()) return seed * 1099511628211ull;
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    const auto end = in.tellg();
    if (end <= 0) return 0;
    const uint64_t size = uint64_t(end);
    SessionArchive hash(nullptr, nullptr, 0);
    hash.mix(&seed, sizeof(seed));
    hash.mix(&size, sizeof(size));
    std::vector<char> buffer(1u << 20);
    const auto head = std::min<uint64_t>(size, buffer.size());
    const auto tail = std::min<uint64_t>(size - head, buffer.size());
    if (!in.seekg(0).read(buffer.data(), head)) return 0;
    hash.mix(buffer.data(), head);
    if (tail) {
        if (!in.seekg(size - tail).read(buffer.data(), tail)) return 0;
        hash.mix(buffer.data(), tail);
    }
    return hash.checksum();
}
} // namespace strata::core
