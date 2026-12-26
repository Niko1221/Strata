// CPU-only regression tests for NCX SSD snapshots.
#include "strata/core/spill_common.hpp"
#include <fstream>
#define XXH_INLINE_ALL
#include "../../../third_party/zstd-dec/common/xxhash.h"
#include "ncx_spill.inc"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    namespace fs = std::filesystem;
    strata::core::SpillNamespace ns;
    std::string error;
    const auto root = fs::temp_directory_path() / ("ncx-test-" + std::to_string(std::random_device{}()));
    CHECK(ns.open(root, error));
    NcxSpillLayout layout{32, 2, 4, 3, 8, 2, 16, 123};
    NcxParkedConv p;
    p.saved_len = 16;
    p.prompt_len = 14;
    p.toks.assign(16, 10);
    p.imgs.push_back({91, 128, 16});
    p.dsa_kv.assign(32, 7);
    p.ckpts.emplace_back();
    auto& c = p.ckpts.back();
    c.toks = p.toks;
    c.imgs = p.imgs;
    c.blob.assign(8, 33);
    const auto base = ns.dir() / ("conv-" + std::to_string(ncx_spill_key(p.toks, p.imgs)));
    const auto bin = base.string() + ".bin", meta = base.string() + ".meta";
    for (bool mtp : {false, true}) {
        if (mtp) {
            c.mtp_ok = true;
            c.hprev = {9, 4, 2};
            p.mtp_mpos = 15;
            p.mtp_w = 4;
            p.mtp_ring.assign(16, 5);
        }
        CHECK(ncx_spill_write(ns.dir().string(), p, layout.config));
        uint64_t size = fs::file_size(bin);
        CHECK(size == ncx_spill_size(p));
        CHECK(ncx_spill_meta_write(bin, p, 77, size, layout.config));
        NcxParkedConv stub, restored;
        uint64_t bytes = 0;
        CHECK(ncx_spill_load(meta, stub, layout, 77, bytes, true));
        CHECK(bytes == size && stub.ckpts.front().blob.empty() && stub.toks == p.toks);
        CHECK(ncx_spill_load(bin, restored, layout, 77, bytes, false));
        CHECK(restored.dsa_kv == p.dsa_kv && restored.mtp_ring == p.mtp_ring);
        CHECK(restored.ckpts.front().hprev == c.hprev && restored.ckpts.front().blob == c.blob);
        CHECK(restored.imgs.size() == 1 && ncx_imgs_match_live(p.imgs, restored.imgs));
        auto wrong = layout;
        ++wrong.config;
        CHECK(!ncx_spill_load(bin, restored, wrong, 77, bytes, false));
        CHECK(!ncx_spill_load(meta, stub, layout, 78, bytes, true));
        wrong = layout;
        ++wrong.kv_per_token;
        CHECK(!ncx_spill_load(bin, restored, wrong, 77, bytes, false));
        // Flip a byte in a buffer whose contents are otherwise opaque.
        auto flip = [](const std::string& path, std::streamoff offset) {
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(offset);
            char b = (char)f.get();
            f.seekp(offset);
            f.put((char)(b ^ 1));
            return bool(f.flush());
        };
        const auto pos = size - 8 - (mtp ? 1 : 9);
        CHECK(flip(bin, pos));
        CHECK(!ncx_spill_load(bin, restored, layout, 77, bytes, false));
        CHECK(flip(bin, pos));
        CHECK(ncx_spill_load(bin, restored, layout, 77, bytes, false));
        CHECK(flip(meta, 36));  // payload size, structurally valid after a bit flip
        uint64_t ignored = 0;
        CHECK(!ncx_spill_load(meta, stub, layout, 77, ignored, true));
        fs::resize_file(bin, --bytes);
        CHECK(!ncx_spill_load(bin, restored, layout, 77, bytes, false));
        fs::resize_file(meta, 13);
        CHECK(!ncx_spill_load(meta, stub, layout, 77, bytes, true));
        fs::remove(bin);
        fs::remove(meta);
    }
    ns.close();
    fs::remove(root);
    std::puts("ncx_spill_test passed");
}
