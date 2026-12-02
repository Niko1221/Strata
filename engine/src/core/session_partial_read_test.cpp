// #7648: session_file_read_prefix reads the part of a session file a restore needs - the checkpoint chosen for the
// prompt and the K/V up to it - and nothing past it.  The full read is the reference: the prefix bytes must be equal.
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no device, no model.
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_partial.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

std::vector<uint8_t> bytes_of(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7u + seed);
    return v;
}

// ids 1000, 1001, ...: every checkpoint's ids are a prefix of a deeper one's.
ConversationCheckpoint checkpoint(size_t tokens, uint8_t seed) {
    ConversationCheckpoint c;
    for (size_t i = 0; i < tokens; ++i) c.ids.push_back(int32_t(1000 + i));
    c.gdn = bytes_of(4099, seed);
    c.ple = bytes_of(77, seed + 1);
    c.tails = bytes_of(301, seed + 2);
    c.dead = bytes_of(64, seed + 3);
    c.block_pos = bytes_of(8, seed + 4);
    c.used = 42 + seed;
    return c;
}

SavedConversation sample(const std::vector<size_t>& ck_depths) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(100 + i);
    s.layer_lo = 0;
    s.layer_hi = 48;
    s.cvec = false;
    s.live = checkpoint(4000, 1);
    for (size_t d : ck_depths) s.checkpoints.push_back(checkpoint(d, uint8_t(2 + d % 5)));
    for (int layer = 0; layer < 2; ++layer) {
        ConversationKv kv;
        kv.format = 2 + layer;
        kv.cells = 4000;
        kv.heads = 2;
        kv.head_dim = 256;
        kv.page_size = 64;
        kv.pooled_rows = 0;
        kv.idx_dim = 128;
        kv.k = pattern(4000 * 12, uint8_t(layer));
        kv.v = pattern(4000 * 12, uint8_t(layer + 10));
        kv.k_scale = pattern(4000 * 4, uint8_t(layer + 20));
        kv.v_scale = pattern(4000 * 4, uint8_t(layer + 30));
        s.kv.push_back(std::move(kv));
    }
    return s;
}

std::vector<int32_t> prompt_prefix(size_t tokens, int32_t diverge_at = -1) {
    std::vector<int32_t> p;
    for (size_t i = 0; i < tokens; ++i) p.push_back(int32_t(1000 + i));
    if (diverge_at >= 0) {
        for (size_t i = (size_t) diverge_at; i < p.size(); ++i) p[i] = int32_t(900000 + i);
    }
    return p;
}

// The first `cells` worth of a part, byte for byte.
std::vector<uint8_t> first_bytes(ConversationBuffer& b, size_t n) {
    std::vector<uint8_t> out(n);
    bool ok = b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        std::memcpy(out.data() + at, p, c);
        return true;
    });
    check(ok, "buffer read");
    return out;
}

}  // namespace

int main() {
    set_env("STRATA_SESSION_PARTIAL", "1");
    check(session_partial_enabled(), "the switch is on for this test");

    const fs::path dir = fs::temp_directory_path() / "strata_partial_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    SessionFileIdentity id;
    id.model = 7;
    id.config = 9;

    // Two checkpoints, both prefixes of the live state: a prompt of 1600 tokens is served by the 1500 one.
    const fs::path f1 = dir / "a.session";
    {
        const SavedConversation image = sample({1024, 1500});
        size_t bytes = 0;
        std::string error;
        check(session_file_write(f1.string(), image, id, bytes, error), "write a.session");
    }
    SavedConversation full;
    size_t full_bytes = 0;
    std::string error;
    check(session_file_read(f1.string(), id, full, full_bytes, error, {}), "read a.session whole");

    V1PartialInfo info;
    check(session_partial_v1_info(f1.string(), id, info, error), "v1 info");
    check(info.live_tokens == 4000, "info: live tokens");
    check(info.ckpt_depths == std::vector<int64_t>({1024, 1500}), "info: checkpoint depths");
    check(info.layers == 2, "info: layers");

    // 1) a prefix prompt: the deepest checkpoint no deeper than the common prefix is the 1500 one
    {
        const auto prompt = prompt_prefix(1600);
        SavedConversation part;
        size_t part_bytes = 0;
        PartialPick pick;
        bool live_would_match = true;
        check(session_file_read_prefix(f1.string(), id, prompt, part, part_bytes, error, {}), "partial read (prefix prompt)");
        pick = session_partial_pick({{}, {}, {}}, prompt, 64, 1024);   // (not the reader's pick: just the rule)
        check(part.live.ids.size() == 1500, "prefix prompt mounts the 1500 checkpoint");
        check(std::equal(part.live.ids.begin(), part.live.ids.end(), full.live.ids.begin()), "mounted ids are the file's prefix");
        check(part.kv.size() == 2, "every layer is present");
        check(part_bytes < full_bytes, "the partial read read less than the whole file");
        // page arithmetic: ceil(1500 / 64) * 64 = 1536 cells
        check(part.kv[0].cells == 1536, "cells are the depth rounded up to a page");
        check(part.kv[1].cells == 1536, "every layer's cells");
        const size_t per_cell = full.kv[0].k.bytes() / 4000;
        const std::vector<uint8_t> want = first_bytes(full.kv[0].k, 1536 * per_cell);
        const std::vector<uint8_t> got = first_bytes(part.kv[0].k, 1536 * per_cell);
        check(want == got, "the K prefix bytes equal the whole file's");
        const size_t v_per_cell = full.kv[1].v.bytes() / 4000;
        check(first_bytes(full.kv[1].v, 1536 * v_per_cell) == first_bytes(part.kv[1].v, 1536 * v_per_cell),
              "the V prefix bytes equal the whole file's");
    }

    // 2) a fork: the common prefix ends at 1200 and every checkpoint is deeper -> the longest-prefix checkpoint mounts
    {
        const fs::path f2 = dir / "b.session";
        const SavedConversation image = sample({1500});
        size_t bytes = 0;
        check(session_file_write(f2.string(), image, id, bytes, error), "write b.session");
        const auto prompt = prompt_prefix(1200, 1200);
        SavedConversation part;
        size_t part_bytes = 0;
        check(session_file_read_prefix(f2.string(), id, prompt, part, part_bytes, error, {}), "partial read (fork prompt)");
        check(part.live.ids.size() == 1500, "a fork mounts the longest-prefix checkpoint");
        check(part.kv[0].cells == 1536, "and its page-rounded cells");
    }

    // 3) too little in common: the read answers no, with a reason
    {
        const auto prompt = prompt_prefix(100, 100);
        SavedConversation part;
        size_t part_bytes = 0;
        const bool ok = session_file_read_prefix(f1.string(), id, prompt, part, part_bytes, error, {});
        check(!ok, "100 shared tokens are not worth a mount");
        check(error.find("no checkpoint shares") != std::string::npos, "and the reason says so");
    }

    // 4) another model's file: refused on the fingerprints
    {
        SessionFileIdentity other = id;
        other.model = 12345;
        SavedConversation part;
        size_t part_bytes = 0;
        check(!session_file_read_prefix(f1.string(), other, prompt_prefix(1600), part, part_bytes, error, {}),
              "another model's file is refused");
    }

    std::printf("session_partial_read_test: %d checks\n", checks);
    fs::remove_all(dir, ec);
    return 0;
}