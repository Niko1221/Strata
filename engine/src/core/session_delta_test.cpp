// #7648: a delta extends a session file - the ids and K/V past the base archive's depth.  Applying it to its base must
// give the image a whole rewrite would have written: the test compares against exactly that, byte for byte.
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no device, no model.
#include "strata/core/conversation_delta.hpp"
#include "strata/core/conversation_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

ConversationBuffer pattern(size_t n, uint8_t seed) {
    ConversationBuffer b;
    b.resize(n);
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) p[i] = uint8_t((at + i) * 131u + seed);
        return true;
    });
    return b;
}

// A conversation of `tokens` tokens with two K/V layers; the K/V grows with the tokens, so depth 2000 and 2600 differ.
SavedConversation image_of(size_t tokens) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(100 + i);
    s.layer_lo = 0;
    s.layer_hi = 48;
    s.cvec = false;
    s.live.ids.clear();
    for (size_t i = 0; i < tokens; ++i) s.live.ids.push_back(int32_t(1000 + i));
    s.live.gdn = std::vector<uint8_t>(4099, 3);
    s.live.ple = std::vector<uint8_t>(77, 4);
    s.live.tails = std::vector<uint8_t>(301, 5);
    s.live.dead = std::vector<uint8_t>(64, 6);
    s.live.block_pos = std::vector<uint8_t>(8, 7);
    for (int layer = 0; layer < 2; ++layer) {
        ConversationKv kv;
        kv.format = 2 + layer;
        kv.cells = (int64_t) tokens;
        kv.heads = 2;
        kv.head_dim = 256;
        kv.page_size = 64;
        kv.pooled_rows = 0;
        kv.idx_dim = 128;
        kv.k = pattern(tokens * 12, uint8_t(layer));
        kv.v = pattern(tokens * 12, uint8_t(layer + 10));
        kv.k_scale = pattern(tokens * 4, uint8_t(layer + 20));
        kv.v_scale = pattern(tokens * 4, uint8_t(layer + 30));
        s.kv.push_back(std::move(kv));
    }
    return s;
}

bool same_image(const SavedConversation& a, const SavedConversation& b, const char* what) {
    if (a.live.ids != b.live.ids) { std::fprintf(stderr, "  ids differ (%s)\n", what); return false; }
    if (a.kv.size() != b.kv.size()) { std::fprintf(stderr, "  layers differ (%s)\n", what); return false; }
    for (size_t li = 0; li < a.kv.size(); ++li) {
        const ConversationKv& x = a.kv[li];
        const ConversationKv& y = b.kv[li];
        if (x.cells != y.cells || x.pooled_rows != y.pooled_rows || x.format != y.format || x.page_size != y.page_size) {
            std::fprintf(stderr, "  layer %zu geometry differs (%s): cells %lld/%lld\n", li, what, (long long) x.cells,
                         (long long) y.cells);
            return false;
        }
        ConversationKv& xm = const_cast<ConversationKv&>(x);
        ConversationKv& ym = const_cast<ConversationKv&>(y);
        for (int p = 0; p < 5; ++p) {
            ConversationBuffer* xb = p == 0 ? &xm.k : p == 1 ? &xm.v : p == 2 ? &xm.k_scale : p == 3 ? &xm.v_scale : &xm.pooled;
            ConversationBuffer* yb = p == 0 ? &ym.k : p == 1 ? &ym.v : p == 2 ? &ym.k_scale : p == 3 ? &ym.v_scale : &ym.pooled;
            if (xb->size() != yb->size()) {
                std::fprintf(stderr, "  layer %zu part %d length differs (%s): %zu/%zu\n", li, p, what, xb->size(),
                             yb->size());
                return false;
            }
            std::vector<uint8_t> xv(xb->size()), yv(yb->size());
            const size_t n = xv.size();
            xb->visit(0, n, [&](uint8_t* q, size_t c, size_t at) { std::memcpy(xv.data() + at, q, c); return true; });
            yb->visit(0, n, [&](uint8_t* q, size_t c, size_t at) { std::memcpy(yv.data() + at, q, c); return true; });
            if (xv != yv) {
                std::fprintf(stderr, "  layer %zu part %d bytes differ (%s)\n", li, p, what);
                return false;
            }
        }
    }
    return true;
}

}  // namespace

int main() {
    set_env("STRATA_SESSION_DELTA", "1");
    check(session_delta_enabled(), "the switch is on for this test");

    const fs::path dir = fs::temp_directory_path() / "strata_delta_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    SessionFileIdentity id;
    id.model = 11;
    id.config = 13;

    const fs::path base = dir / "base.session";
    const fs::path whole = dir / "whole.session";
    const fs::path d1 = dir / "base.session.d1";

    {
        size_t bytes = 0;
        std::string error;
        check(session_file_write(base.string(), image_of(2000), id, bytes, error), "write the base (2000)");
        check(session_file_write(whole.string(), image_of(2600), id, bytes, error), "write the reference (2600)");
    }
    const size_t base_size = (size_t) fs::file_size(base, ec);

    size_t delta_bytes = 0;
    {
        std::string error;
        check(session_delta_write(d1.string(), base.string(), image_of(2600), 2000, id, delta_bytes, error),
              "write the delta (2000 -> 2600)");
        check(delta_bytes < base_size, "the delta is smaller than the archive it extends");
    }

    SavedConversation applied;
    size_t read_bytes = 0;
    {
        std::string error;
        check(session_delta_read(base.string(), {d1.string()}, id, applied, read_bytes, error, {}),
              "read base + delta");
    }
    SavedConversation reference;
    {
        size_t bytes = 0;
        std::string error;
        check(session_file_read(whole.string(), id, reference, bytes, error, {}), "read the reference（2600）");
    }
    check(applied.live.ids.size() == 2600, "the applied image holds every token");
    check(same_image(applied, reference, "base + delta"), "base + delta equals the whole rewrite, byte for byte");

    // a second delta on top of the first: the chain
    const fs::path d2 = dir / "base.session.d2";
    {
        std::string error;
        size_t bytes = 0;
        check(session_delta_write(d2.string(), whole.string(), image_of(3000), 2600, id, bytes, error),
              "write a second delta (2600 -> 3000)");
    }
    SavedConversation chained;
    {
        std::string error;
        size_t bytes = 0;
        check(session_delta_read(base.string(), {d1.string(), d2.string()}, id, chained, bytes, error, {}),
              "read the chain");
    }
    {
        SavedConversation reference3 = image_of(3000);
        const fs::path whole3 = dir / "whole3.session";
        size_t bytes = 0;
        std::string error;
        check(session_file_write(whole3.string(), reference3, id, bytes, error), "write the 3000 reference");
        SavedConversation r3;
        check(session_file_read(whole3.string(), id, r3, bytes, error, {}), "read the 3000 reference");
        check(same_image(chained, r3, "base + two deltas"), "a chain of two equals the whole rewrite");
    }

    // refusals: a chain that does not line up, and another model's delta
    {
        std::string error;
        SavedConversation bad;
        size_t bytes = 0;
        check(!session_delta_read(whole.string(), {d1.string()}, id, bad, bytes, error, {}),
              "a delta does not apply to another base");
        check(error.find("does not line up") != std::string::npos, "and the reason says so");
        SessionFileIdentity other = id;
        other.model = 999;
        SavedConversation bad2;
        check(!session_delta_read(base.string(), {d1.string()}, other, bad2, bytes, error, {}),
              "another model's delta is refused");
    }
    // a delta whose bytes were touched fails its checksum
    {
        std::string body;
        {
            std::ifstream f(d1.string(), std::ios::binary);
            body.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            body[body.size() / 2] = (char) (body[body.size() / 2] ^ 0xff);
        }
        const fs::path broken = dir / "broken.delta";
        { std::ofstream f(broken.string(), std::ios::binary); f.write(body.data(), (std::streamsize) body.size()); }
        std::string error;
        SavedConversation bad;
        size_t bytes = 0;
        check(!session_delta_read(base.string(), {broken.string()}, id, bad, bytes, error, {}),
              "a damaged delta is refused");
    }

    std::printf("session_delta_test: %d checks\n", checks);
    fs::remove_all(dir, ec);
    return 0;
}