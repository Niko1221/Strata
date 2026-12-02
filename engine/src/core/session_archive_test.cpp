// #7648: a directory archive - content-addressed segments, hard links shared with the archive it extends.
// The test checks three things: the extended archive equals a whole write byte for byte; extending writes only the
// changed segments (the rest are linked); and it still reads after its base is deleted.
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no device, no model.
#include "strata/core/conversation_archive.hpp"
#include "strata/core/conversation_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

std::vector<uint8_t> bytes_vec(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7u + seed);
    return v;
}

ConversationBuffer pattern(size_t n, uint8_t seed) {
    ConversationBuffer b;
    b.resize(n);
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) p[i] = uint8_t((at + i) * 131u + seed);
        return true;
    });
    return b;
}

// A conversation of `tokens` tokens whose K/V grows with it: 4 KiB of K and V per token, 512 B per scale, so a 1 MiB
// segment is 256 tokens.  The depths are multiples of that: an archive ends on a segment boundary, which is what makes
// an extension share everything up to its tail (the engine page-aligns its depths for the same reason).
SavedConversation image_of(size_t tokens, size_t checkpoints = 0) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(100 + i);
    s.layer_lo = 0;
    s.layer_hi = 48;
    s.cvec = false;
    for (size_t i = 0; i < tokens; ++i) s.live.ids.push_back(int32_t(1000 + i));
    s.live.gdn = bytes_vec(4099, 3);
    s.live.ple = bytes_vec(77, 4);
    s.live.tails = bytes_vec(301, 5);
    s.live.dead = bytes_vec(64, 6);
    s.live.block_pos = bytes_vec(8, 7);
    s.live.used = 42;
    for (int layer = 0; layer < 2; ++layer) {
        ConversationKv kv;
        kv.format = 2 + layer;
        kv.cells = (int64_t) tokens;
        kv.heads = 2;
        kv.head_dim = 256;
        kv.page_size = 64;
        kv.pooled_rows = 0;
        kv.idx_dim = 128;
        kv.k = pattern(tokens * 4096, uint8_t(layer));
        kv.v = pattern(tokens * 4096, uint8_t(layer + 10));
        kv.k_scale = pattern(tokens * 512, uint8_t(layer + 20));
        kv.v_scale = pattern(tokens * 512, uint8_t(layer + 30));
        s.kv.push_back(std::move(kv));
    }
    for (size_t ci = 0; ci < checkpoints; ++ci) {
        ConversationCheckpoint c;
        for (size_t i = 0; i < 512 * (ci + 1); ++i) c.ids.push_back(int32_t(1000 + i));
        c.gdn = bytes_vec(1024, uint8_t(ci));
        c.used = 7 + ci;
        s.checkpoints.push_back(std::move(c));
    }
    return s;
}

std::vector<uint8_t> bytes_of(ConversationBuffer& b, size_t from, size_t n) {
    std::vector<uint8_t> v(n);
    if (n && !b.visit(from, n, [&](const uint8_t* q, size_t cn, size_t at) {
            std::memcpy(v.data() + (at - from), q, cn);
            return true;
        })) {
        std::fprintf(stderr, "  cannot read a buffer\n");
        std::exit(1);
    }
    return v;
}

bool same_image(SavedConversation& a, SavedConversation& b, const char* what) {
    if (a.live.ids != b.live.ids) { std::fprintf(stderr, "  ids differ (%s)\n", what); return false; }
    if (a.checkpoints.size() != b.checkpoints.size()) { std::fprintf(stderr, "  checkpoint count differs (%s)\n", what); return false; }
    for (size_t i = 0; i < a.checkpoints.size(); ++i)
        if (a.checkpoints[i].ids != b.checkpoints[i].ids || a.checkpoints[i].used != b.checkpoints[i].used) {
            std::fprintf(stderr, "  checkpoint %zu differs (%s)\n", i, what);
            return false;
        }
    if (a.kv.size() != b.kv.size()) { std::fprintf(stderr, "  layers differ (%s)\n", what); return false; }
    for (size_t li = 0; li < a.kv.size(); ++li) {
        ConversationKv& x = a.kv[li];
        ConversationKv& y = b.kv[li];
        if (x.cells != y.cells || x.format != y.format) { std::fprintf(stderr, "  layer %zu geometry differs (%s)\n", li, what); return false; }
        ConversationBuffer* xp[5] = {&x.k, &x.v, &x.k_scale, &x.v_scale, &x.pooled};
        ConversationBuffer* yp[5] = {&y.k, &y.v, &y.k_scale, &y.v_scale, &y.pooled};
        for (int p = 0; p < 5; ++p) {
            if (xp[p]->size() != yp[p]->size()) { std::fprintf(stderr, "  layer %zu part %d length differs (%s)\n", li, p, what); return false; }
            if (bytes_of(*xp[p], 0, xp[p]->size()) != bytes_of(*yp[p], 0, yp[p]->size())) {
                std::fprintf(stderr, "  layer %zu part %d bytes differ (%s)\n", li, p, what);
                return false;
            }
        }
    }
    return true;
}

size_t dir_bytes(const fs::path& dir) {
    size_t n = 0;
    std::error_code ec;
    for (const auto& e : fs::recursive_directory_iterator(dir, ec))
        if (e.is_regular_file()) n += (size_t) e.file_size();
    return n;
}

}  // namespace

int main() {
    set_env("STRATA_SESSION_ARCHIVE", "1");
    check(session_archive_enabled(), "the switch is on for this test");

    const fs::path dir = fs::temp_directory_path() / "strata_archive_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    SessionFileIdentity id;
    id.model = 17;
    id.config = 19;

    const fs::path a = dir / "a.archive";
    const fs::path b = dir / "b.archive";
    const fs::path c = dir / "c.archive";

    ArchiveWriteStats sa;
    std::string error;
    check(session_archive_write(a.string(), image_of(2048, 2), id, "", sa, error), "write the 2048 archive");
    const size_t a_written = sa.written;
    check(sa.segments > 0 && sa.linked == 0, "the first archive links nothing");

    ArchiveWriteStats sb;
    SavedConversation bigger = image_of(2816, 2);
    check(session_archive_write(b.string(), bigger, id, a.string(), sb, error), "write the 2816 archive over the 2048 one");
    check(sb.linked > 0, "the extension reused its base's segments");
    check(sb.written < a_written / 2, "and wrote well under a fresh write of the same size");
    std::printf("archive: base wrote %zu bytes, the extension wrote %zu and linked %zu (%zu segments)\n", a_written,
                sb.written, sb.linked, sb.segments);

    // the reference: a whole write of the same image
    ArchiveWriteStats sc;
    check(session_archive_write(c.string(), image_of(2816, 2), id, "", sc, error), "write the 2816 archive whole");
    check(sc.written > sb.written * 2, "the whole write is far bigger than the extension");

    SavedConversation from_b;
    size_t read_bytes = 0;
    if (!session_archive_read(b.string(), id, from_b, read_bytes, error, {}))
        std::fprintf(stderr, "  read the extension: %s\n", error.c_str());
    check(from_b.live.ids.size() == 2816, "read the extension");
    SavedConversation reference;
    check(session_archive_read(c.string(), id, reference, read_bytes, error, {}), "read the reference");
    check(same_image(from_b, reference, "extension vs whole write"),
          "the extension equals a whole write, byte for byte");

    // the base is not needed to read the extension
    fs::remove_all(a, ec);
    SavedConversation after_base_gone;
    check(session_archive_read(b.string(), id, after_base_gone, read_bytes, error, {}), "read with the base deleted");
    check(same_image(after_base_gone, reference, "base deleted"), "the linked segments still hold the bytes");

    // refusals: another model, and a segment that went missing
    {
        SessionFileIdentity other = id;
        other.model = 777;
        SavedConversation bad;
        check(!session_archive_read(b.string(), other, bad, read_bytes, error, {}), "another model is refused");
        check(error.find("another model") != std::string::npos, "and the reason says so");
    }
    {
        // remove one segment the manifest names
        std::ifstream f((b / "manifest.txt").string());
        std::string line, victim;
        while (std::getline(f, line)) {
            const size_t sp = line.find("live.gdn ");
            if (sp == 0) { std::istringstream is(line.substr(9)); is >> victim; break; }
        }
        check(!victim.empty(), "the manifest names the gdn segments");
        fs::remove(b / victim, ec);
        SavedConversation bad;
        check(!session_archive_read(b.string(), id, bad, read_bytes, error, {}), "a missing segment is refused");
        check(error.find("missing segment") != std::string::npos, "and the reason says so");
    }

    std::printf("session_archive_test: %d checks\n", checks);
    fs::remove_all(dir, ec);
    return 0;
}