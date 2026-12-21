// tests/q4lite/q4_file_test.cpp - CPU only, no model: Q4File and the .strata reader refuse a tensor the file does not
// hold, by name, before anything is read or allocated for it.  The fixture is written here: a 16 KiB-layout .strata
// whose Section 1 holds one F32[16] tensor "w" and whose Section 0 is a qwen4_moe manifest in a zstd frame of one raw
// block (the bundled zstd is decode-only).
//
//   1. the well-formed file opens, and "w" reads back as bytes and as floats;
//   2. a tensor whose offset is near 2^64: refused as running past its section.  The check was `off + bytes > length`,
//      which wraps for such an offset, and the read went to the bytes before Section 1 instead;
//   3. a manifest offset, byte count or dimension that is negative or not an integer: refused at open, naming the tensor
//      and the field.  The uint64_t casts made -16 the near-2^64 offset of case 2;
//   4. a manifest shape whose element count does not fit an int64_t: refused at open (numel() multiplied unchecked);
//   5. a byte count larger than the section: refused before the buffer is sized - it was sized first, so the file chose
//      the allocation;
//   6. a shape the tensor's bytes do not hold: read_float refuses it before sizing its output (the same), and a count
//      whose byte size wraps does not slip through;
//   7. StrataFileReader::read_at past the end of the file: refused before the seek, naming the numbers, and the
//      destination is left as it was (a short read used to copy the file's tail into it first).
#include "strata/q4lite/q4_file.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using strata::q4lite::Q4File;
using strata::q4lite::TensorInfo;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

template <class T> void put(std::vector<uint8_t>& b, size_t at, T v) {
    if (b.size() < at + sizeof(T)) b.resize(at + sizeof(T), 0);
    std::memcpy(b.data() + at, &v, sizeof(T));
}

// A zstd frame holding `text` as one raw block (as tests/quant/strata_reader_layout_test.cpp writes it).
std::vector<uint8_t> zstd_raw_frame(const std::string& text) {
    std::vector<uint8_t> f;
    const uint32_t magic = 0xFD2FB528u, n = static_cast<uint32_t>(text.size());
    f.resize(4);
    std::memcpy(f.data(), &magic, 4);
    f.push_back(0xA0);  // single segment, 4-byte content size, no checksum, no dictionary
    for (int i = 0; i < 4; ++i) f.push_back(static_cast<uint8_t>(n >> (8 * i)));
    const uint32_t bh = 1u | (n << 3);  // last block, raw
    for (int i = 0; i < 3; ++i) f.push_back(static_cast<uint8_t>(bh >> (8 * i)));
    f.insert(f.end(), text.begin(), text.end());
    return f;
}

constexpr uint64_t kPage = 16384;
const char* kW = "\"format\":\"F32\",\"shape\":[16],\"offset\":0,\"bytes\":64";   // "w" as it really is

// A qwen4_moe manifest (every config value at its default) with one trunk tensor "w" described by `w`.
std::string manifest(const std::string& w) {
    return "{\"config\":{\"model_type\":\"qwen4_moe\",\"text_config\":{}},\"trunk_tensors\":[{\"name\":\"w\"," + w + "}]}";
}

// The header page, Section 1 (the 64 bytes of "w": 0, 0.5, 1, ... 7.5) at 16 KiB, Section 0 (the manifest) at 32 KiB.
std::filesystem::path write_q4(const std::string& man) {
    const std::vector<uint8_t> frame = zstd_raw_frame(man);
    const uint64_t off[6] = {2 * kPage, kPage, 0, 0, 0, 0}, len[6] = {frame.size(), 64, 0, 0, 0, 0};
    std::vector<uint8_t> f(2 * kPage + frame.size(), 0);
    const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(f.data(), magic, 8);
    put<uint32_t>(f, 8, 1);   // flags (format minor 1)
    put<uint16_t>(f, 12, 0);  // profile
    put<uint16_t>(f, 14, 6);  // num_sections
    for (int i = 0; i < 6; ++i) {
        const size_t e = 0x20 + static_cast<size_t>(i) * 64;   // the 16 KiB layout's table
        put<uint64_t>(f, e + 0, off[i]);
        put<uint64_t>(f, e + 8, len[i]);
        put<uint32_t>(f, e + 48, static_cast<uint32_t>(i));
    }
    for (int k = 0; k < 16; ++k) put<float>(f, kPage + 4 * k, 0.5f * k);
    std::memcpy(f.data() + 2 * kPage, frame.data(), frame.size());
    const auto path = std::filesystem::temp_directory_path() / "strata_q4_file_test.strata";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(f.data()), static_cast<std::streamsize>(f.size()));
    return path;
}

// Opens a file whose "w" is described by `w`; the error of the open ("" when it opened).
std::string open_error(const std::string& w) {
    const auto path = write_q4(manifest(w));
    Q4File f;
    std::string err;
    const bool ok = f.open(path.string(), err);
    f.close();
    std::filesystem::remove(path);
    return ok ? std::string() : err;
}
}  // namespace

int main() {
    std::printf("q4_file_test\n");
    const auto path = write_q4(manifest(kW));
    Q4File f;
    std::string err;
    const bool opened = f.open(path.string(), err);
    check(opened, "a well-formed file opens");
    if (!opened) {
        std::printf("  (%s)\n", err.c_str());
        std::filesystem::remove(path);
        std::printf("q4_file_test: %d FAILED\n", g_fail);
        return 1;
    }
    const TensorInfo* w = f.man().find("w");
    check(w != nullptr, "the manifest's trunk table has \"w\"");
    if (!w) {
        std::filesystem::remove(path);
        std::printf("q4_file_test: %d FAILED\n", g_fail);
        return 1;
    }
    {
        std::vector<uint8_t> raw;
        std::vector<float> v;
        const bool rb = f.read_tensor(*w, 1, raw, err);
        const bool rf = f.read_float(*w, 1, v, err);
        check(rb && raw.size() == 64 && rf && v.size() == 16 && v[0] == 0.0f && v[15] == 7.5f,
              "\"w\" reads back as its 64 bytes and as its 16 floats");
    }
    {
        TensorInfo t = *w;
        t.off = UINT64_MAX - 15;   // off + 64 wraps to 48, inside the 64-byte section
        uint8_t buf[64];
        std::memset(buf, 0xAB, sizeof buf);
        err.clear();
        const bool ok = f.read_tensor(t, 1, buf, err);
        check(!ok && has(err, "runs past its section"), "an offset near 2^64: refused as running past its section");
        if (ok) std::printf("  (read 64 bytes from 16 before Section 1)\n");
    }
    {
        struct Bad {
            const char* w;
            const char* field;
            const char* what;
        };
        const Bad bad[] = {
            {"\"format\":\"F32\",\"shape\":[16],\"offset\":-16,\"bytes\":64", "offset", "manifest offset -16: refused at open, naming the tensor and the field"},
            {"\"format\":\"F32\",\"shape\":[16],\"offset\":0,\"bytes\":64.5", "bytes", "manifest bytes 64.5: refused at open, naming the tensor and the field"},
            {"\"format\":\"F32\",\"shape\":[-16],\"offset\":0,\"bytes\":64", "shape", "manifest dimension -16: refused at open, naming the tensor and the field"},
            {"\"format\":\"F32\",\"shape\":[4294967296,4294967296],\"offset\":0,\"bytes\":64", "shape",
             "manifest shape of 2^64 elements: refused at open, naming the tensor"},
        };
        for (const Bad& c : bad) {
            const std::string e = open_error(c.w);
            check(!e.empty() && has(e, "tensor w") && has(e, c.field), c.what);
            if (e.empty()) std::printf("  (opened)\n");
        }
    }
    {
        TensorInfo t = *w;
        t.bytes = 1u << 20;   // 1 MiB from a 64-byte section
        std::vector<uint8_t> out;
        err.clear();
        const bool ok = f.read_tensor(t, 1, out, err);
        check(!ok && has(err, "runs past its section"), "a byte count larger than its section: refused");
        check(out.capacity() == 0, "  before the buffer was sized");
        if (out.capacity()) std::printf("  (%zu bytes allocated first)\n", out.capacity());
    }
    {
        TensorInfo t = *w;
        t.shape = {int64_t(1) << 20};   // 1M floats from 64 bytes
        std::vector<float> out;
        err.clear();
        bool ok = f.read_float(t, 1, out, err);
        check(!ok && has(err, "byte count"), "a shape its bytes do not hold: read_float refuses it");
        check(out.capacity() == 0, "  before the output was sized");
        if (out.capacity()) std::printf("  (%zu floats allocated first)\n", out.capacity());
        t.shape = {(int64_t(1) << 62) + 16};   // times 4 bytes wraps to 64
        out.clear();
        err.clear();
        std::string threw;
        ok = true;
        try {
            ok = f.read_float(t, 1, out, err);
        } catch (const std::exception& e) {
            threw = e.what();
        }
        check(!ok && threw.empty() && has(err, "byte count"), "  a count whose byte size wraps: refused, not thrown");
        if (!threw.empty()) std::printf("  (threw: %s)\n", threw.c_str());
    }
    {
        const strata::artifact::StrataFileReader& rd = f.reader();
        const uint64_t size = rd.file_size();
        uint8_t buf[64];
        std::memset(buf, 0xAB, sizeof buf);
        err.clear();
        bool ok = rd.read_at(size - 8, buf, sizeof buf, err);
        bool kept = true;
        for (uint8_t b : buf) kept = kept && b == 0xAB;
        check(!ok && has(err, "past the end of the file"), "read_at past the end of the file: refused, naming it");
        check(kept, "  the destination is left as it was");
        if (!ok && !has(err, "past the end of the file")) std::printf("  (%s)\n", err.c_str());
        err.clear();
        ok = rd.read_at(UINT64_MAX - 8, buf, sizeof buf, err);
        check(!ok && has(err, "past the end of the file"), "  an offset near 2^64: the same refusal");
    }
    f.close();
    std::filesystem::remove(path);
    std::printf(g_fail ? "q4_file_test: %d FAILED\n" : "q4_file_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
