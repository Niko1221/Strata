#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program {

// GENI / BGENI pictures by reference.  The server's picture cache keeps one SVE1 record per picture (int32 'SVE1', n,
// nx, ny, n_embd, then n x n_embd float32).  A request's embeddings file used to be every one of its records copied
// together, written by the server and read whole by the engine at every turn: 2 GiB twice for a conversation that holds
// 128 screenshots, though a turn that continues it reads none of them.  An engine that says "svem" in READY is sent a
// manifest instead:
//
//   SVEM 1
//   <n> <nx> <ny> <record path>        one line per picture, in prompt order; the path is the rest of the line (UTF-8)
//
// The pictures' cells and keys come from these lines alone; a record is read only when its picture ends past the cell
// the request starts reading at.  The server keeps the records until the request ends.
struct PictureRecord {
    int64_t n = 0, nx = 0, ny = 0;
    std::string path;
};

inline constexpr std::string_view kPictureManifest = "SVEM 1";

// `f` open at its start: true when it is a manifest, with its pictures in `out` (or `err` when a line is not
// "<n> <nx> <ny> <path>" with n = nx x ny); false, `f` back at its start, when it holds SVE1 records.
inline bool read_picture_manifest(std::FILE* f, std::vector<PictureRecord>& out, std::string& err) {
    out.clear();
    char head[kPictureManifest.size()];
    if (std::fread(head, 1, sizeof head, f) != sizeof head || std::string_view(head, sizeof head) != kPictureManifest) {
        std::rewind(f);
        return false;
    }
    std::string text;
    char buf[4096];
    for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, got);
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(at, end - at);
        at = end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        PictureRecord r;
        const char* p = line.c_str();
        char* e = nullptr;
        r.n = std::strtoll(p, &e, 10);
        r.nx = std::strtoll(e, &e, 10);
        r.ny = std::strtoll(e, &e, 10);
        if (*e == ' ') r.path = e + 1;
        if (r.n < 1 || r.n > INT32_MAX || r.nx < 1 || r.nx > r.n || r.ny < 1 || r.ny > r.n || r.nx * r.ny != r.n ||
            r.path.empty()) {
            err = "bad picture manifest line: " + line;
            return true;
        }
        out.push_back(std::move(r));
    }
    return true;
}

// Picture `r`'s rows (n x n_embd float32) from its record into `dst`; false with `err` when the record cannot be read or
// is not that picture's (another header, or fewer rows).
inline bool read_picture_rows(const PictureRecord& r, int64_t n_embd, float* dst, std::string& err) {
    const std::filesystem::path path(std::u8string_view(reinterpret_cast<const char8_t*>(r.path.data()), r.path.size()));
    std::ifstream f(path, std::ios::binary);
    int32_t hdr[5] = {};
    if (!f.read(reinterpret_cast<char*>(hdr), sizeof hdr)) {
        err = "cannot read the picture record " + r.path;
        return false;
    }
    if (hdr[0] != 0x31455653 || hdr[1] != r.n || hdr[2] != r.nx || hdr[3] != r.ny || hdr[4] != n_embd) {
        err = "the picture record " + r.path + " is not the picture the manifest names";
        return false;
    }
    const std::streamsize bytes = (std::streamsize) (r.n * n_embd * (int64_t) sizeof(float));
    if (!f.read(reinterpret_cast<char*>(dst), bytes)) {
        err = "the picture record " + r.path + " is shorter than its header says";
        return false;
    }
    return true;
}

}  // namespace strata::program
