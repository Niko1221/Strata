// strata/artifact/pack_file.hpp - a prepared file (a pack's dense.bin, a draft layer's dense.bin / experts.bin) that is
// either the bytes themselves, or a MAP: a small text file that says where each byte range comes from in the model's own
// GGUF and how it is converted.  tools/qwen4_direct.py writes maps, so a model runs from the files as they were
// downloaded, with no second copy of the weights on the disk.
//
//   strata pack map v1
//   size <bytes>
//   src <file size> <path>                                   (0-based, in order; a relative path is beside the map)
//   seg <dst_off> <dst_bytes> <src> <src_off> <conv>         (ascending, not overlapping; a gap reads as zeros)
//
// conv: copy | q8_0-bf16 (34 B per 32 values -> 64 B, nearest-even) | f32-bf16 (the high 16 bits, exact for a value that
// is BF16's) | bf16-f16 (nearest-even).  These are the conversions tools/iq_pack.py and tools/qwen4_mtp_rt.py write.
#pragma once

#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace strata {

class PackFile {
public:
    /// Opens `path` (a plain file or a map); nullptr and `err` when it cannot be read.
    static std::unique_ptr<PackFile> open(const std::string& path, std::string& err) {
        std::unique_ptr<PackFile> p(new PackFile());
        p->path_ = path;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "cannot open " + path; return nullptr; }
        p->files_.push_back(f);
        if (!file_size(f, p->size_)) { err = "cannot read " + path; return nullptr; }
        char head[sizeof kMagic] = {0};
        const size_t got = std::fread(head, 1, sizeof kMagic - 1, f);
        if (got == sizeof kMagic - 1 && std::memcmp(head, kMagic, got) == 0 && !p->parse_map(err)) return nullptr;
        return p;
    }
    /// The bytes the file stands for (a map's `size`, not the map's own length).
    static bool size_of(const std::string& path, uint64_t& out) {
        std::string err;
        const auto p = open(path, err);
        if (!p) return false;
        out = p->size_;
        return true;
    }
    ~PackFile() {
        for (std::FILE* f : files_)
            if (f) std::fclose(f);
    }
    PackFile(const PackFile&) = delete;
    PackFile& operator=(const PackFile&) = delete;

    uint64_t size() const { return size_; }
    /// The stream of a plain file (for read-ahead hints), nullptr for a map.
    std::FILE* plain() const { return map_ ? nullptr : files_[0]; }

    /// Reads [off, off + n) into `dst`; false past the end or on a read error.
    bool read_at(uint64_t off, void* dst, uint64_t n) {
        if (off > size_ || n > size_ - off) return false;
        if (!map_) return fread_at(files_[0], off, dst, n);
        uint8_t* out = (uint8_t*) dst;
        auto it = std::upper_bound(segs_.begin(), segs_.end(), off, [](uint64_t o, const Seg& s) { return o < s.dst; });
        if (it != segs_.begin()) --it;
        const uint64_t end = off + n;
        uint64_t at = off;
        for (; it != segs_.end() && it->dst < end; ++it) {
            const uint64_t s_end = it->dst + it->bytes;
            if (s_end <= at) continue;
            if (it->dst > at) {
                std::memset(out + (at - off), 0, (size_t) (it->dst - at));
                at = it->dst;
            }
            const uint64_t take = std::min(end, s_end) - at;
            if (!read_seg(*it, at - it->dst, out + (at - off), take)) return false;
            at += take;
        }
        if (at < end) std::memset(out + (at - off), 0, (size_t) (end - at));
        return true;
    }

private:
    static constexpr char kMagic[] = "strata pack map v1\n";
    enum class Conv { Copy, Q8ToBf16, F32ToBf16, Bf16ToF16 };
    struct Seg {
        uint64_t dst = 0, bytes = 0, src_off = 0;
        size_t src = 0;
        Conv conv = Conv::Copy;
    };

    PackFile() = default;

    static bool seek(std::FILE* f, uint64_t off, int whence) {
#if defined(_WIN32)
        return _fseeki64(f, (long long) off, whence) == 0;
#else
        return fseeko(f, (off_t) off, whence) == 0;
#endif
    }
    static bool file_size(std::FILE* f, uint64_t& out) {
        if (!seek(f, 0, SEEK_END)) return false;
#if defined(_WIN32)
        const long long n = _ftelli64(f);
#else
        const long long n = (long long) ftello(f);
#endif
        if (n < 0 || !seek(f, 0, SEEK_SET)) return false;
        out = (uint64_t) n;
        return true;
    }
    static bool fread_at(std::FILE* f, uint64_t off, void* dst, uint64_t n) {
        return n == 0 || (seek(f, off, SEEK_SET) && std::fread(dst, 1, (size_t) n, f) == (size_t) n);
    }
    /// A conversion's smallest step: bytes in, bytes out.
    static void unit(Conv c, uint64_t& in, uint64_t& out) {
        in = c == Conv::Q8ToBf16 ? 34 : c == Conv::F32ToBf16 ? 4 : c == Conv::Bf16ToF16 ? 2 : 1;
        out = c == Conv::Q8ToBf16 ? 64 : c == Conv::Copy ? 1 : 2;
    }

    bool parse_map(std::string& err) {
        const auto bad = [&](const std::string& why) {
            err = path_ + ": " + why + " (write it again with tools/qwen4_direct.py)";
            return false;
        };
        map_ = true;
        if (size_ > (64ull << 20)) return bad("the map is too large");
        std::string text((size_t) size_, '\0');
        if (!fread_at(files_[0], 0, text.data(), size_)) return bad("the map cannot be read");
        std::fclose(files_[0]);
        files_.clear();
        size_ = 0;
        std::vector<uint64_t> src_size;
        std::istringstream in(text);
        std::string line;
        std::getline(in, line);   // the magic
        uint64_t last = 0;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream is(line);
            std::string key;
            is >> key;
            if (key == "size") {
                if (!(is >> size_)) return bad("a malformed size line");
            } else if (key == "src") {
                uint64_t want = 0, have = 0;
                std::string p;
                if (!(is >> want) || !std::getline(is >> std::ws, p)) return bad("a malformed src line");
                while (!p.empty() && p.back() == '\r') p.pop_back();
                if (p.empty()) return bad("a malformed src line");
                const bool absolute = p[0] == '/' || p[0] == '\\' || (p.size() > 1 && p[1] == ':');
                if (!absolute) p = path_.substr(0, path_.find_last_of("/\\") + 1) + p;
                std::FILE* f = std::fopen(p.c_str(), "rb");
                if (!f) { err = path_ + ": the model file it reads from is missing: " + p; return false; }
                files_.push_back(f);
                if (!file_size(f, have) || have != want) return bad("the model file changed since it was written: " + p);
                src_size.push_back(have);
            } else if (key == "seg") {
                Seg s;
                std::string c;
                if (!(is >> s.dst >> s.bytes >> s.src >> s.src_off >> c)) return bad("a malformed seg line");
                if (c == "copy") s.conv = Conv::Copy;
                else if (c == "q8_0-bf16") s.conv = Conv::Q8ToBf16;
                else if (c == "f32-bf16") s.conv = Conv::F32ToBf16;
                else if (c == "bf16-f16") s.conv = Conv::Bf16ToF16;
                else return bad("an unknown conversion '" + c + "'");
                uint64_t ui = 1, uo = 1;
                unit(s.conv, ui, uo);
                if (s.dst < last || s.bytes == 0 || s.bytes % uo || s.dst > size_ || s.bytes > size_ - s.dst || s.src >= files_.size())
                    return bad("a seg line out of order or out of range");
                const uint64_t need = s.bytes / uo * ui;
                if (s.src_off > src_size[s.src] || need > src_size[s.src] - s.src_off)
                    return bad("a seg line past the end of the model file");
                last = s.dst + s.bytes;
                segs_.push_back(s);
            } else {
                return bad("an unknown line '" + key + "'");
            }
        }
        return size_ != 0 || bad("no size line");
    }

    bool read_seg(const Seg& s, uint64_t at, uint8_t* dst, uint64_t n) {
        std::FILE* f = files_[s.src];
        if (s.conv == Conv::Copy) return fread_at(f, s.src_off + at, dst, n);
        uint64_t ui = 1, uo = 1;
        unit(s.conv, ui, uo);
        constexpr uint64_t kUnits = 1u << 14;
        in_.resize((size_t) (kUnits * ui));
        out_.resize((size_t) (kUnits * uo));
        while (n) {
            const uint64_t first = at / uo, skip = at % uo;
            const uint64_t units = std::min(kUnits, (skip + n + uo - 1) / uo);
            if (!fread_at(f, s.src_off + first * ui, in_.data(), units * ui)) return false;
            convert(s.conv, in_.data(), out_.data(), units);
            const uint64_t take = std::min(n, units * uo - skip);
            std::memcpy(dst, out_.data() + skip, (size_t) take);
            dst += take;
            at += take;
            n -= take;
        }
        return true;
    }

    /// Nearest-even, for finite values (the writer refuses others).
    static uint16_t bf16_nearest(float v) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    static void convert(Conv c, const uint8_t* in, uint8_t* out, uint64_t units) {
        for (uint64_t i = 0; i < units; ++i) {
            if (c == Conv::Q8ToBf16) {
                const uint8_t* b = in + i * 34;
                uint16_t h;
                std::memcpy(&h, b, 2);
                const float d = strata::kernels::f32_from_f16(h);
                for (int j = 0; j < 32; ++j) {
                    const uint16_t v = bf16_nearest(d * (float) (int8_t) b[2 + j]);
                    std::memcpy(out + i * 64 + j * 2, &v, 2);
                }
            } else if (c == Conv::F32ToBf16) {
                std::memcpy(out + i * 2, in + i * 4 + 2, 2);
            } else {   // Bf16ToF16
                uint16_t h;
                std::memcpy(&h, in + i * 2, 2);
                const uint32_t u = (uint32_t) h << 16;
                float v;
                std::memcpy(&v, &u, 4);
                const uint16_t o = strata::kernels::f16_from_f32(v);
                std::memcpy(out + i * 2, &o, 2);
            }
        }
    }

    std::string path_;
    std::vector<std::FILE*> files_;   ///< the plain file, or a map's sources
    std::vector<Seg> segs_;
    std::vector<uint8_t> in_, out_;
    uint64_t size_ = 0;
    bool map_ = false;
};

}  // namespace strata
