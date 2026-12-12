// src/core/fitq_reader.cpp - FITQ v1 mmap container reader & streaming JSON header parser.
#include "strata/core/fitq_reader.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {

namespace {

bool parse_code(const std::string& s, FitqCode& out) {
    if (s == "t2") { out = FitqCode::T2; return true; }
    if (s == "t2p5") { out = FitqCode::T2p5; return true; }
    if (s == "t3") { out = FitqCode::T3; return true; }
    if (s == "t3p5") { out = FitqCode::T3p5; return true; }
    if (s == "t4") { out = FitqCode::T4; return true; }
    if (s == "t5") { out = FitqCode::T5; return true; }
    if (s == "t6") { out = FitqCode::T6; return true; }
    if (s == "plain8") { out = FitqCode::Plain8; return true; }
    return false;
}

FitqKind parse_kind(const std::string& s) {
    if (s == "exact") return FitqKind::Exact;
    if (s == "packed") return FitqKind::Packed;
    if (s == "plain8") return FitqKind::Plain8;
    if (s == "int8row") return FitqKind::Int8Row;
    if (s == "signs") return FitqKind::Signs;
    return FitqKind::Unknown;
}

class JsonCursor {
public:
    JsonCursor(const char* data, size_t len) : p_(data), end_(data + len) {}

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    char peek() const { return p_ < end_ ? *p_ : '\0'; }

    bool consume(char ch, std::string& err) {
        skip_ws();
        if (p_ >= end_ || *p_ != ch) {
            err = std::string("FITQ JSON: expected '") + ch + "'";
            return false;
        }
        ++p_;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') { err = "FITQ JSON: expected string"; return false; }
        ++p_;
        out.clear();
        const char* seg = p_;
        while (p_ < end_) {
            const char c = *p_;
            if (c == '"') {
                if (p_ > seg) out.append(seg, static_cast<size_t>(p_ - seg));
                ++p_;
                return true;
            }
            if (c == '\\') {
                if (p_ > seg) out.append(seg, static_cast<size_t>(p_ - seg));
                ++p_;
                if (p_ >= end_) { err = "FITQ JSON: unterminated escape"; return false; }
                const char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end_ - p_ < 4) { err = "FITQ JSON: short \\u escape"; return false; }
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = p_[i];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                            else { err = "FITQ JSON: invalid \\u hex"; return false; }
                        }
                        p_ += 4;
                        out.push_back(code < 0x80 ? static_cast<char>(code) : '?');
                        break;
                    }
                    default: err = "FITQ JSON: unknown escape"; return false;
                }
                seg = p_;
                continue;
            }
            ++p_;
        }
        err = "FITQ JSON: unterminated string";
        return false;
    }

    bool parse_int64(int64_t& out, std::string& err) {
        skip_ws();
        if (p_ >= end_) { err = "FITQ JSON: expected int"; return false; }
        bool neg = false;
        if (*p_ == '-') { neg = true; ++p_; }
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') { err = "FITQ JSON: bad int"; return false; }
        uint64_t v = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            v = v * 10u + static_cast<uint64_t>(*p_ - '0');
            ++p_;
        }
        out = neg ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
        return true;
    }

    bool parse_double(double& out, std::string& err) {
        skip_ws();
        if (p_ >= end_) { err = "FITQ JSON: expected number"; return false; }
        const char* start = p_;
        if (*p_ == '-') ++p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ == start) { err = "FITQ JSON: bad number"; return false; }
        char buf[64];
        const size_t n = static_cast<size_t>(p_ - start);
        if (n >= sizeof(buf)) { err = "FITQ JSON: number too long"; return false; }
        std::memcpy(buf, start, n);
        buf[n] = '\0';
        char* ep = nullptr;
        out = std::strtod(buf, &ep);
        if (ep != buf + n) { err = "FITQ JSON: strtod failed"; return false; }
        return true;
    }

    bool skip_value(std::string& err) {
        skip_ws();
        if (p_ >= end_) { err = "FITQ JSON: unexpected EOF"; return false; }
        const char c = *p_;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp, err);
        }
        if (c == '{') {
            ++p_;
            skip_ws();
            if (peek() == '}') { ++p_; return true; }
            std::string k;
            for (;;) {
                if (!parse_string(k, err)) return false;
                if (!consume(':', err)) return false;
                if (!skip_value(err)) return false;
                skip_ws();
                if (peek() == ',') { ++p_; continue; }
                if (peek() == '}') { ++p_; return true; }
                err = "FITQ JSON: expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            skip_ws();
            if (peek() == ']') { ++p_; return true; }
            for (;;) {
                if (!skip_value(err)) return false;
                skip_ws();
                if (peek() == ',') { ++p_; continue; }
                if (peek() == ']') { ++p_; return true; }
                err = "FITQ JSON: expected ',' or ']'";
                return false;
            }
        }
        if (c == 't') {
            if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) { p_ += 4; return true; }
            err = "FITQ JSON: bad literal";
            return false;
        }
        if (c == 'f') {
            if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return true; }
            err = "FITQ JSON: bad literal";
            return false;
        }
        if (c == 'n') {
            if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) { p_ += 4; return true; }
            err = "FITQ JSON: bad literal";
            return false;
        }
        double dummy = 0.0;
        return parse_double(dummy, err);
    }

    bool parse_parts(FitqTensor& t, std::string& err) {
        if (!consume('{', err)) return false;
        skip_ws();
        if (peek() == '}') { ++p_; return true; }
        std::string pname;
        for (;;) {
            if (!parse_string(pname, err)) return false;
            if (!consume(':', err)) return false;
            if (!consume('[', err)) return false;
            int64_t off = 0, sz = 0;
            if (!parse_int64(off, err)) return false;
            if (!consume(',', err)) return false;
            if (!parse_int64(sz, err)) return false;
            if (!consume(']', err)) return false;
            if (off < 0 || sz < 0) { err = "FITQ JSON: negative part range"; return false; }
            FitqPart part{static_cast<uint64_t>(off), static_cast<uint64_t>(sz)};
            if (pname == "data") t.data = part;
            else if (pname == "streams") t.streams = part;
            else if (pname == "u8") t.u8 = part;
            else if (pname == "s_row") t.s_row = part;
            else if (pname == "out_signs") t.out_signs = part;
            else if (pname == "scale") t.scale = part;
            else if (pname == "bits") t.bits = part;
            skip_ws();
            if (peek() == ',') { ++p_; continue; }
            if (peek() == '}') { ++p_; return true; }
            err = "FITQ JSON: expected ',' or '}' in parts";
            return false;
        }
    }

    bool parse_tensor_record(FitqTensor& t, std::string& err) {
        if (!consume('{', err)) return false;
        skip_ws();
        if (peek() == '}') { ++p_; return true; }
        std::string key, sval;
        bool has_unit = false;
        for (;;) {
            if (!parse_string(key, err)) return false;
            if (!consume(':', err)) return false;
            if (key == "kind") {
                if (!parse_string(sval, err)) return false;
                t.kind = parse_kind(sval);
                if (t.kind == FitqKind::Plain8) t.code = FitqCode::Plain8;
            } else if (key == "code") {
                if (!parse_string(sval, err)) return false;
                if (!parse_code(sval, t.code)) {
                    err = "FITQ JSON: unsupported code '" + sval + "'";
                    return false;
                }
            } else if (key == "dtype") {
                if (!parse_string(t.dtype, err)) return false;
            } else if (key == "role") {
                if (!parse_string(t.role, err)) return false;
            } else if (key == "sign_in") {
                skip_ws();
                if (peek() == 'n') {
                    if (!skip_value(err)) return false;
                } else {
                    if (!parse_string(t.sign_in, err)) return false;
                }
            } else if (key == "layer") {
                int64_t v = -1;
                if (!parse_int64(v, err)) return false;
                t.layer = static_cast<int32_t>(v);
            } else if (key == "rot_in") {
                int64_t v = 1;
                if (!parse_int64(v, err)) return false;
                t.rot_in = static_cast<uint32_t>(v);
            } else if (key == "rot_out") {
                int64_t v = 1;
                if (!parse_int64(v, err)) return false;
                t.rot_out = static_cast<uint32_t>(v);
            } else if (key == "unit") {
                if (!parse_double(t.unit, err)) return false;
                has_unit = true;
            } else if (key == "shape") {
                if (!consume('[', err)) return false;
                t.shape.clear();
                skip_ws();
                if (peek() != ']') {
                    for (;;) {
                        int64_t d = 0;
                        if (!parse_int64(d, err)) return false;
                        t.shape.push_back(d);
                        skip_ws();
                        if (peek() == ',') { ++p_; continue; }
                        if (peek() == ']') break;
                        err = "FITQ JSON: expected ',' or ']' in shape";
                        return false;
                    }
                }
                ++p_;
            } else if (key == "parts") {
                if (!parse_parts(t, err)) return false;
            } else {
                if (!skip_value(err)) return false;
            }
            skip_ws();
            if (peek() == ',') { ++p_; continue; }
            if (peek() == '}') { ++p_; break; }
            err = "FITQ JSON: expected ',' or '}' in tensor record";
            return false;
        }
        if (t.kind == FitqKind::Plain8 && !has_unit) t.unit = 1.0;
        return true;
    }

private:
    const char* p_;
    const char* end_;
};

}  // namespace

FitqFile::~FitqFile() { close(); }

FitqFile::FitqFile(FitqFile&& o) noexcept
    : path_(std::move(o.path_)),
#ifdef _WIN32
      win_file_(o.win_file_),
      win_map_(o.win_map_),
#else
      fd_(o.fd_),
#endif
      base_(o.base_),
      file_size_(o.file_size_),
      payload_base_(o.payload_base_),
      version_(o.version_),
      tensors_(std::move(o.tensors_)) {
#ifdef _WIN32
    o.win_file_ = nullptr;
    o.win_map_ = nullptr;
#else
    o.fd_ = -1;
#endif
    o.base_ = nullptr;
    o.file_size_ = 0;
    o.payload_base_ = 0;
    o.version_ = 0;
}

FitqFile& FitqFile::operator=(FitqFile&& o) noexcept {
    if (this != &o) {
        close();
        path_ = std::move(o.path_);
#ifdef _WIN32
        win_file_ = o.win_file_;
        win_map_ = o.win_map_;
        o.win_file_ = nullptr;
        o.win_map_ = nullptr;
#else
        fd_ = o.fd_;
        o.fd_ = -1;
#endif
        base_ = o.base_;
        file_size_ = o.file_size_;
        payload_base_ = o.payload_base_;
        version_ = o.version_;
        tensors_ = std::move(o.tensors_);
        o.base_ = nullptr;
        o.file_size_ = 0;
        o.payload_base_ = 0;
        o.version_ = 0;
    }
    return *this;
}

void FitqFile::close() {
    tensors_.clear();
#ifdef _WIN32
    if (base_ != nullptr) ::UnmapViewOfFile(base_);
    if (win_map_ != nullptr) ::CloseHandle(static_cast<HANDLE>(win_map_));
    if (win_file_ != nullptr) ::CloseHandle(static_cast<HANDLE>(win_file_));
    win_map_ = nullptr;
    win_file_ = nullptr;
#else
    if (base_ != nullptr && file_size_ > 0) {
        ::munmap(const_cast<uint8_t*>(base_), static_cast<size_t>(file_size_));
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    base_ = nullptr;
    file_size_ = 0;
    payload_base_ = 0;
    version_ = 0;
    path_.clear();
}

bool FitqFile::open(const std::string& path, std::string& err) {
    close();
#ifdef _WIN32
    HANDLE hf = ::CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        err = "FITQ: cannot open '" + path + "'";
        return false;
    }
    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(hf, &li) || li.QuadPart < 16) {
        ::CloseHandle(hf);
        err = "FITQ: file too small or GetFileSizeEx failed: '" + path + "'";
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(li.QuadPart);
    HANDLE hm = ::CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) {
        ::CloseHandle(hf);
        err = "FITQ: CreateFileMappingA failed for '" + path + "'";
        return false;
    }
    void* map = ::MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (map == nullptr) {
        ::CloseHandle(hm);
        ::CloseHandle(hf);
        err = "FITQ: MapViewOfFile failed for '" + path + "'";
        return false;
    }
    win_file_ = static_cast<void*>(hf);
    win_map_ = static_cast<void*>(hm);
    base_ = static_cast<const uint8_t*>(map);
    file_size_ = fsz;
    path_ = path;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "FITQ: cannot open '" + path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        err = "FITQ: file too small or fstat failed: '" + path + "'";
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    void* map = ::mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        ::close(fd);
        err = "FITQ: mmap failed for '" + path + "': " + std::strerror(errno);
        return false;
    }
    fd_ = fd;
    base_ = static_cast<const uint8_t*>(map);
    file_size_ = fsz;
    path_ = path;
#endif

    if (std::memcmp(base_, "FITQ", 4) != 0) {
        close();
        err = "FITQ: invalid magic (expected 'FITQ')";
        return false;
    }
    uint32_t ver = 0, hlen = 0, flags = 0;
    std::memcpy(&ver, base_ + 4, 4);
    std::memcpy(&hlen, base_ + 8, 4);
    std::memcpy(&flags, base_ + 12, 4);
    (void) flags;
    if (ver != 1) {
        close();
        err = "FITQ: unsupported container version " + std::to_string(ver) + " (expected 1)";
        return false;
    }
    const uint64_t pbase = (16ull + static_cast<uint64_t>(hlen) + 63ull) & ~63ull;
    if (pbase > fsz) {
        close();
        err = "FITQ: header_len exceeds file size";
        return false;
    }
    version_ = ver;
    payload_base_ = pbase;

    JsonCursor cur(reinterpret_cast<const char*>(base_ + 16), static_cast<size_t>(hlen));
    if (!cur.consume('{', err)) { close(); return false; }
    cur.skip_ws();
    bool saw_tensors = false;
    if (cur.peek() != '}') {
        std::string key;
        for (;;) {
            if (!cur.parse_string(key, err)) { close(); return false; }
            if (!cur.consume(':', err)) { close(); return false; }
            if (key == "tensors") {
                saw_tensors = true;
                if (!cur.consume('{', err)) { close(); return false; }
                cur.skip_ws();
                tensors_.reserve(36000);
                if (cur.peek() != '}') {
                    std::string tname;
                    for (;;) {
                        if (!cur.parse_string(tname, err)) { close(); return false; }
                        if (!cur.consume(':', err)) { close(); return false; }
                        FitqTensor rec;
                        rec.name = tname;
                        if (!cur.parse_tensor_record(rec, err)) {
                            err = "FITQ tensor '" + tname + "': " + err;
                            close();
                            return false;
                        }
                        tensors_.emplace(std::move(tname), std::move(rec));
                        cur.skip_ws();
                        if (cur.peek() == ',') {
                            if (!cur.consume(',', err)) { close(); return false; }
                            continue;
                        }
                        if (cur.peek() == '}') {
                            if (!cur.consume('}', err)) { close(); return false; }
                            break;
                        }
                        err = "FITQ JSON: expected ',' or '}' in tensors map";
                        close();
                        return false;
                    }
                } else {
                    if (!cur.consume('}', err)) { close(); return false; }
                }
            } else {
                if (!cur.skip_value(err)) { close(); return false; }
            }
            cur.skip_ws();
            if (cur.peek() == ',') {
                if (!cur.consume(',', err)) { close(); return false; }
                continue;
            }
            if (cur.peek() == '}') {
                if (!cur.consume('}', err)) { close(); return false; }
                break;
            }
            err = "FITQ JSON: expected ',' or '}' at root";
            close();
            return false;
        }
    }
    if (!saw_tensors || tensors_.empty()) {
        close();
        err = "FITQ: header contains no tensors";
        return false;
    }
    return true;
}

const FitqTensor* FitqFile::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const uint8_t* FitqFile::part_ptr(const FitqPart& p, std::string& err) const {
    if (!base_) { err = "FITQ: file not open"; return nullptr; }
    if (p.size == 0) { err = "FITQ: empty part"; return nullptr; }
    if (p.offset > file_size_ - payload_base_ || p.size > file_size_ - payload_base_ - p.offset) {
        err = "FITQ: part out of file bounds";
        return nullptr;
    }
    return base_ + payload_base_ + p.offset;
}

}  // namespace strata::core
