// Host-only test for the HIP conversation-spill file format
// (hip/glimmer_conversation_spill.hpp): round-trip, identity rejection,
// header/payload checksum rejection, truncation, and garbage deletion inputs.
#include "hip/glimmer_conversation_spill.hpp"

#include <filesystem>
#include <iostream>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

strata::glimmer::spill::Geometry geo() {
    strata::glimmer::spill::Geometry g;
    g.n_layers = 3;
    g.n_kv = 2;
    g.head_dim = 4;
    g.max_ctx = 100;
    g.global_mode = 0;
    g.swa_mode = 0;
    g.sw_win = 8;
    g.ring_cap = 8;
    g.global_row_bytes = 16;
    g.swa_row_bytes = 16;
    g.sw_pattern = {0, 1, 1};
    return g;
}

strata::glimmer::spill::Snapshot snapshot(const strata::glimmer::spill::Geometry& g) {
    strata::glimmer::spill::Snapshot s;
    s.geo = g;
    s.token_count = 12;
    s.tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    s.swa_oldest = 12 - 8;
    for (int li = 0; li < 3; ++li) {
        strata::glimmer::spill::Layer l;
        l.kind = g.sw_pattern[li] != 0 ? 1 : 0;
        l.rows = l.kind ? 8 : 12;
        l.k.assign((size_t)(l.rows * 16), (uint8_t)(li * 7 + 1));
        l.v.assign((size_t)(l.rows * 16), (uint8_t)(li * 11 + 2));
        s.layers.push_back(std::move(l));
    }
    return s;
}

void corrupt_byte(const std::string& path, uint64_t offset) {
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    check(f != nullptr, "corrupt: open");
    if (!f) return;
    std::fseek(f, (long) offset, SEEK_SET);
    unsigned char b = 0;
    std::fread(&b, 1, 1, f);
    b ^= 0xFF;
    std::fseek(f, (long) offset, SEEK_SET);
    std::fwrite(&b, 1, 1, f);
    std::fclose(f);
}
}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() / "glimmer-spill-test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto path = root / "conv.bin";
    const auto g = geo();
    const auto id = strata::core::SessionFileIdentity{111, 222};
    const auto snap = snapshot(g);

    std::string err;
    check(strata::glimmer::spill::write_file(path.string(), snap, id, err),
          "write round-trip source: " + err);
    strata::glimmer::spill::Snapshot out;
    check(strata::glimmer::spill::read_file(path.string(), id, g, out, err),
          "read back: " + err);
    check(out.token_count == snap.token_count && out.tokens == snap.tokens &&
          out.swa_oldest == snap.swa_oldest && out.layers.size() == snap.layers.size(),
          "snapshot fields match");
    check(out.layers[0].k == snap.layers[0].k && out.layers[2].v == snap.layers[2].v,
          "layer payloads match");

    // Header peek (pre-planner pin): modes and ctx come back, corrupt header refused.
    {
        strata::glimmer::spill::Geometry peeked;
        std::string perr;
        check(strata::glimmer::spill::peek_header(path.string(), peeked, perr) &&
              peeked.global_mode == 0 && peeked.swa_mode == 0 && peeked.max_ctx == 100 &&
              peeked.ring_cap == 8 && peeked.global_row_bytes == 16,
              "peek_header returns saved geometry");
        corrupt_byte(path.string(), 56);  // header checksum byte
        check(!strata::glimmer::spill::peek_header(path.string(), peeked, perr),
              "peek_header refuses a corrupt header");
        check(strata::glimmer::spill::write_file(path.string(), snap, id, err), "rewrite after peek corruption");
    }

    // Ring cap is capacity, not identity: a larger current ring still restores,
    // a smaller one (cannot hold the saved window) is refused.
    {
        auto big = g; big.ring_cap = 16;
        strata::glimmer::spill::Snapshot out2;
        check(strata::glimmer::spill::read_file(path.string(), id, big, out2, err),
              "larger current ring_cap restores");
        auto small = g; small.ring_cap = 4;
        strata::glimmer::spill::Snapshot out3;
        check(!strata::glimmer::spill::read_file(path.string(), id, small, out3, err),
              "smaller current ring_cap refused");
    }

    // Wrong model / config identity: refused before payload parse.
    strata::glimmer::spill::Snapshot bad;
    check(!strata::glimmer::spill::read_file(path.string(), {999, 222}, g, bad, err),
          "model fingerprint mismatch refused");
    check(!strata::glimmer::spill::read_file(path.string(), {111, 999}, g, bad, err),
          "config fingerprint mismatch refused");

    // Geometry mismatch (different KV mode): refused.
    auto g2 = g;
    g2.global_mode = 1;
    check(!strata::glimmer::spill::read_file(path.string(), id, g2, bad, err),
          "geometry mismatch refused");

    // Header checksum: flip a payload-size byte in the header.
    check(strata::glimmer::spill::write_file(path.string(), snap, id, err), "rewrite for header corruption");
    corrupt_byte(path.string(), 32);
    check(!strata::glimmer::spill::read_file(path.string(), id, g, bad, err),
          "header checksum mismatch refused");

    // Payload checksum: flip a payload byte (header still valid).
    check(strata::glimmer::spill::write_file(path.string(), snap, id, err), "rewrite for payload corruption");
    corrupt_byte(path.string(), 64 + 11 * 8 + 4);
    check(!strata::glimmer::spill::read_file(path.string(), id, g, bad, err),
          "payload checksum mismatch refused");

    // Truncated file: refused.
    {
        std::filesystem::resize_file(path, 40);
    }
    check(!strata::glimmer::spill::read_file(path.string(), id, g, bad, err),
          "truncated file refused");

    // Garbage file: magic refused.
    {
        std::FILE* f = std::fopen(path.string().c_str(), "wb");
        check(f != nullptr, "garbage: open");
        if (f) { std::fwrite("not a spill file at all, just garbage bytes", 1, 40, f); std::fclose(f); }
    }
    check(!strata::glimmer::spill::read_file(path.string(), id, g, bad, err),
          "garbage file refused");

    // Failed write leaves the previous good file untouched.
    check(strata::glimmer::spill::write_file(path.string(), snap, id, err), "rewrite good file");
    auto broken = snap;
    broken.layers[0].k.pop_back();  // shape no longer matches geometry
    check(!strata::glimmer::spill::write_file(path.string(), broken, id, err),
          "invalid snapshot write refused");
    check(strata::glimmer::spill::read_file(path.string(), id, g, bad, err),
          "previous file still readable after refused write");

    // fp-<hex> names.
    check(strata::glimmer::spill::persist_name(0xabc) == "fp-0000000000000abc",
          "persist_name format");
    check(strata::glimmer::spill::is_persist_name("fp-0000000000000abc") &&
          !strata::glimmer::spill::is_persist_name("fp-xyz") &&
          !strata::glimmer::spill::is_persist_name("pid-1"),
          "is_persist_name");

    if (failures) {
        std::cerr << "glimmer_conversation_spill_test: " << failures << " failures\n";
        return 1;
    }
    std::cout << "glimmer_conversation_spill_test: ok\n";
    return 0;
}
