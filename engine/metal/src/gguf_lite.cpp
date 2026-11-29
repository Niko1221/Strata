// metal/src/gguf_lite.cpp - see gguf_lite.h.
#include "gguf_lite.h"

#include "ref_quant.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

namespace gguf {

namespace {
struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (p + sizeof(T) > end) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || p + n > end) { ok = false; return {}; }
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
};
// value types: 0 u8 1 i8 2 u16 3 i16 4 u32 5 i32 6 f32 7 bool 8 string 9 array 10 u64 11 i64 12 f64
size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return 0;
}
double scalar_num(Reader& r, uint32_t t) {
    switch (t) {
        case 0: return r.get<uint8_t>(); case 1: return r.get<int8_t>(); case 2: return r.get<uint16_t>();
        case 3: return r.get<int16_t>(); case 4: return r.get<uint32_t>(); case 5: return r.get<int32_t>();
        case 6: return r.get<float>(); case 7: return r.get<uint8_t>(); case 10: return (double)r.get<uint64_t>();
        case 11: return (double)r.get<int64_t>(); case 12: return r.get<double>();
    }
    r.ok = false;
    return 0;
}
}  // namespace

bool File::open(const std::string& p, std::string& err) {
    path = p;
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + p; return false; }
    struct stat st;
    fstat(fd, &st);
    file_bytes = (size_t)st.st_size;
    const size_t page = (size_t)getpagesize();
    map_bytes = (file_bytes + page - 1) / page * page;
    map = mmap(nullptr, map_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) { map = nullptr; err = "mmap failed: " + p; return false; }
    Reader r{(const uint8_t*)map, (const uint8_t*)map + file_bytes};
    if (r.get<uint32_t>() != 0x46554747u) { err = "not a GGUF file"; return false; }
    if (r.get<uint32_t>() != 3) { err = "GGUF version is not 3"; return false; }
    const uint64_t n_t = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (t == 8) meta_str[key] = r.str();
        else if (t == 9) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            // Only the two Gemma4 geometry arrays are materialized; every other array
            // (notably tokenizer.ggml.tokens) is skipped without being instantiated.
            const bool want = r.ok && (key == "gemma4.attention.head_count_kv" ||
                                       key == "gemma4.attention.sliding_window_pattern");
            if (!r.ok) {
                // The outer loop condition ends parsing; nothing further to skip.
            } else if (et == 8) {
                if (want) dropped.push_back(key);  // string elements are not numeric
                for (uint64_t k = 0; k < n && r.ok; ++k) r.str();
            } else {
                const size_t sz = scalar_size(et);
                // Bool arrays are numeric (0/1): the sliding-window pattern arrives
                // that way.  Only nested arrays (et 9) are not numeric.
                const bool numeric = (et != 9 && sz > 0);
                uint64_t total = 0;
                bool fits = (sz > 0) && (n <= UINT64_MAX / (uint64_t)sz);
                if (fits) {
                    total = n * (uint64_t)sz;
                    fits = total <= (uint64_t)(r.end - r.p);
                }
                if (!fits) {
                    // The declared length disagrees with the remaining bytes (or the
                    // element count overflows): the payload cannot be skipped safely,
                    // so the header ends here.  No out-of-bounds read is attempted.
                    r.ok = false;
                } else if (!numeric) {
                    // Nested-array element type: not numeric, treated as absent.
                    if (want) dropped.push_back(key);
                    r.p += (size_t)total;
                } else if (want) {
                    std::vector<double> v;
                    for (uint64_t k = 0; k < n; ++k) v.push_back(scalar_num(r, et));
                    if (r.ok) meta_num_vec[key] = std::move(v);
                    else dropped.push_back(key);
                } else {
                    r.p += (size_t)total;
                }
            }
        } else {
            const double v = scalar_num(r, t);
            meta_num[key] = v;
            if (key == "general.alignment") align = (uint64_t)v == 0 ? 32 : (uint64_t)v;
        }
    }
    std::vector<Tensor> ts;
    for (uint64_t i = 0; i < n_t && r.ok; ++i) {
        Tensor t;
        t.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        for (uint32_t k = 0; k < nd; ++k) t.shape.push_back(r.get<uint64_t>());
        t.type = (int)r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        ts.push_back(t);
    }
    if (!r.ok) { err = "truncated GGUF header"; return false; }
    const uint64_t pos = (uint64_t)(r.p - (const uint8_t*)map);
    const uint64_t data = (pos + align - 1) / align * align;
    for (Tensor& t : ts) {
        // Checked element count: a malformed shape must not overflow the product.
        uint64_t n = 1;
        bool ok = true;
        for (uint64_t d : t.shape) {
            if (d != 0 && n > UINT64_MAX / d) { ok = false; break; }
            n *= d;
        }
        // Unknown block types carry no size: skip the tensor so lookups get nullptr
        // (callers already check for nullptr).  Never divide by zero, never abort.
        const int be = ok ? ref::block_elems(t.type) : 0;
        if (!ok || be <= 0 || !ref::block_known(t.type)) { dropped.push_back(t.name); continue; }
        if (n % (uint64_t)be != 0) { dropped.push_back(t.name); continue; }  // partial block: unsizable
        const uint64_t bb = (uint64_t)ref::block_bytes(t.type);
        if (n / (uint64_t)be > UINT64_MAX / bb) { dropped.push_back(t.name); continue; }
        const uint64_t nb = n / (uint64_t)be * bb;
        // Tensor offsets are relative to the data section; anything landing outside
        // the file is malformed and skipped, so no consumer can read out of bounds.
        if (t.offset > UINT64_MAX - data) { dropped.push_back(t.name); continue; }
        const uint64_t off = t.offset + data;
        if (off > file_bytes || nb > (uint64_t)file_bytes - off) { dropped.push_back(t.name); continue; }
        t.offset = off;
        t.bytes = nb;
        tensors[t.name] = t;
    }
    return true;
}

File::~File() {
    if (map) munmap(map, map_bytes);
}

}  // namespace gguf
