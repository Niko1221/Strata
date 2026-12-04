// (asserts stay on in a Release build: the test is its own check)
#undef NDEBUG
#include "strata/program/picture_records.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using strata::program::PictureRecord;
using strata::program::read_picture_manifest;
using strata::program::read_picture_rows;

namespace {
namespace fs = std::filesystem;

fs::path u8(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }
std::string utf8(const fs::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

void write(const fs::path& p, const std::string& bytes) {
    std::ofstream(p, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
}

std::string record(int32_t n, int32_t nx, int32_t ny, int32_t dim, float first) {
    const int32_t hdr[5] = {0x31455653, n, nx, ny, dim};
    std::string out(reinterpret_cast<const char*>(hdr), sizeof hdr);
    for (int32_t i = 0; i < n * dim; ++i) {
        const float v = first + (float) i;
        out.append(reinterpret_cast<const char*>(&v), sizeof v);
    }
    return out;
}

bool manifest(const fs::path& p, std::vector<PictureRecord>& out, std::string& err) {
    std::FILE* f = std::fopen(p.string().c_str(), "rb");
    assert(f != nullptr);
    const bool is = read_picture_manifest(f, out, err);
    if (!is) assert(std::ftell(f) == 0);   // a file of records is read from its start, as before
    std::fclose(f);
    return is;
}
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "strata-picture-records-test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    // a user folder with a space and a letter outside ASCII: the record path is UTF-8 on every system
    const std::string spaced = utf8(dir) + "/J\xC3\xBCrgen M";
    fs::create_directories(u8(spaced));
    const std::string a = spaced + "/a.sve", b = utf8(dir / "b.sve");
    write(u8(a), record(6, 3, 2, 4, 100.0f));
    write(u8(b), record(2, 2, 1, 4, 500.0f));
    std::vector<PictureRecord> pics;
    std::string err;

    // the files of SVE1 records the server wrote before (and still writes for an older engine) are not manifests
    write(dir / "combined.sve", record(6, 3, 2, 4, 100.0f) + record(2, 2, 1, 4, 500.0f));
    assert(!manifest(dir / "combined.sve", pics, err) && err.empty() && pics.empty());

    write(dir / "req.svem", "SVEM 1\n6 3 2 " + a + "\r\n2 2 1 " + b + "\n");
    assert(manifest(dir / "req.svem", pics, err) && err.empty());
    assert(pics.size() == 2 && pics[0].n == 6 && pics[0].nx == 3 && pics[0].ny == 2 && pics[0].path == a);
    assert(pics[1].n == 2 && pics[1].nx == 2 && pics[1].ny == 1 && pics[1].path == b);

    std::vector<float> rows(6 * 4, -1.0f);
    assert(read_picture_rows(pics[0], 4, rows.data(), err) && err.empty());
    for (int i = 0; i < 6 * 4; ++i) assert(rows[(size_t) i] == 100.0f + (float) i);
    assert(read_picture_rows(pics[1], 4, rows.data(), err) && rows[0] == 500.0f && rows[7] == 507.0f);

    // a record that is not the picture the manifest names, one cut short, one that is gone, another width
    PictureRecord other = pics[0];
    other.nx = 2;
    other.ny = 3;
    assert(!read_picture_rows(other, 4, rows.data(), err) && err.find("not the picture") != std::string::npos);
    err.clear();
    assert(!read_picture_rows(pics[0], 8, rows.data(), err) && !err.empty());
    err.clear();
    write(dir / "short.sve", record(6, 3, 2, 4, 0.0f).substr(0, 20 + 4 * 23));
    PictureRecord cut = pics[0];
    cut.path = utf8(dir / "short.sve");
    assert(!read_picture_rows(cut, 4, rows.data(), err) && err.find("shorter") != std::string::npos);
    err.clear();
    PictureRecord gone = pics[1];
    gone.path = utf8(dir / "gone.sve");
    assert(!read_picture_rows(gone, 4, rows.data(), err) && err.find("cannot read") != std::string::npos);

    int bad = 0;
    for (const std::string& line : std::vector<std::string>{"6 3 3 " + b, "6 3 2", "6 3 2 ", "x 3 2 " + b, "0 0 0 " + b, "-6 -3 2 " + b,
                                   "4611686018427387904 2147483648 2147483648 " + b}) {
        err.clear();
        write(dir / "bad.svem", "SVEM 1\n2 2 1 " + b + "\n" + line + "\n");
        assert(manifest(dir / "bad.svem", pics, err) && err.find("bad picture manifest line") != std::string::npos);
        ++bad;
    }
    err.clear();
    write(dir / "empty.svem", "SVEM 1\n");
    assert(manifest(dir / "empty.svem", pics, err) && err.empty() && pics.empty());

    fs::remove_all(dir);
    std::cout << "picture_records_test OK (" << bad << " bad lines refused)\n";
    return 0;
}
