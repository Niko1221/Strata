// Cleanroom comprehensive unit & 32-session 3-tier stress test for Hy4.1-Flash ARCH-15:
//   1. 32 interleaved sessions overflow Tier-2 RAM (4-slot cap) -> spill cleanly to Tier-3 SSD (STHY4PK2)
//      -> ALL 32 restore back with 100% bit-exact KV/SWA/indexer/42KB-heat/image-hash fidelity and 0 lost contexts!
//   2. Backwards-compatible STHY4PK1 (v1) reader + STHY4PK2 (v2) writer verification.
//   3. Vision session with SessionImageSpan spills to SSD, restores matching image prefix, rejects mismatched
//      same-size image hashes, and stores distinct same-token/different-image sessions without filename collision!
//   4. Sub-agent / copy-on-restore protection: restoring main chat promotes to MRU and protects main chat from
//      eviction while a short sub-agent/title prompt parks; oversized chats spill directly to SSD!
//   5. Crash/corruption safety: truncated file, flipped header bit, flipped payload bit, wrong model_key /
//      geometry_key / kv_format, and stale `.stpark.tmp.*` cleanup on startup all verified with 0 crash!
//   6. Disk-space free floor guard (>= 4 GiB floor) and max_files / max_bytes LRU eviction verified deterministically!
//   7. Cross-restart SSD adoption: fresh Session3TierManager on the same dir discovers & restores prior sessions!
//   8. Stage-1 Cleanroom Adapter compile + functional end-to-end tests for ALL 3 non-CUDA backends:
//      - HIP   (`engine/src/hy4flash/run/hy4_convcache_3tier.h`)
//      - SYCL  (`engine/src/hy4flash/sycl/sy_convcache_3tier.h`)
//      - Metal (`engine/metal/src/hy4flash_gguf/metal_convcache_3tier.h`)

#include "strata/hy4flash_gguf/session_disk.hpp"
#include "strata/hy4flash_gguf/session_3tier.hpp"

#include "../../src/hy4flash/run/hy4_convcache_3tier.h"
#include "../../src/hy4flash/sycl/sy_convcache_3tier.h"
#include "../../metal/src/hy4flash_gguf/metal_convcache_3tier.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

std::filesystem::path make_temp_dir(const char* tag) {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path p = fs::temp_directory_path() / (std::string("strata_3tier_") + tag + "_" + std::to_string(stamp));
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

struct DirGuard {
    std::filesystem::path path;
    ~DirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

strata::hy4_flash::SessionPayload make_session(int sid, uint64_t mkey, uint64_t gkey, uint32_t kvfmt,
                                               int n_tokens = 64, std::size_t rows_sz = 4096,
                                               std::size_t rings_sz = 1024,
                                               std::vector<strata::hy4_flash::SessionImageSpan> spans = {}) {
    strata::hy4_flash::SessionPayload p;
    p.kv_format = kvfmt;
    p.model_key = mkey;
    p.geometry_key = gkey;
    p.ring_min_pos = 0;
    p.ids.resize(static_cast<std::size_t>(n_tokens));
    for (int t = 0; t < n_tokens; ++t) {
        // Shared system prefix [0..8), unique conversation tokens [8..n_tokens)
        p.ids[static_cast<std::size_t>(t)] = (t < 8) ? (1000 + t) : (10000 + sid * 1000 + t);
    }
    p.image_spans = std::move(spans);
    p.rows.resize(rows_sz);
    for (std::size_t i = 0; i < rows_sz; ++i)
        p.rows[i] = static_cast<uint8_t>((sid * 37 + i * 13) & 0xFF);
    p.rings.resize(rings_sz);
    for (std::size_t i = 0; i < rings_sz; ++i)
        p.rings[i] = static_cast<uint8_t>((sid * 53 + i * 7 + 3) & 0xFF);
    // 42 KB compact uint16_t expert heat vector (41 layers x 512 experts = 20,992 entries)
    p.heat.assign(20992, 0);
    p.heat[static_cast<std::size_t>(sid % 20992)] = static_cast<uint16_t>(500 + sid);
    p.heat[20991 - static_cast<std::size_t>(sid % 100)] = static_cast<uint16_t>(900 + sid);
    p.meta = {static_cast<uint8_t>(sid & 0xFF), 0x5A, 0xA5, static_cast<uint8_t>((sid >> 4) & 0xFF)};
    return p;
}

void test_32_session_cascade_and_cross_restart() {
    using namespace strata::hy4_flash;
    DirGuard dg{make_temp_dir("32sess")};
    const uint64_t mkey = session_hash_string("hy41-flash-iq2_ch-stress");
    const uint64_t gkey = session_hash_string("geom-42-512-64-swa");
    const uint32_t kvfmt = 2;

    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = 16ull << 20;   // ample bytes for 4 slots
    cfg.ram_max_slots = 4;               // ONLY 4 RAM slots -> forces 28 spills to Tier-3 SSD!
    cfg.ssd_dir = dg.path.string();
    cfg.ssd_max_bytes = 64ull << 20;
    cfg.ssd_max_files = 64;
    cfg.ssd_min_free_bytes = 0;          // isolate cascade logic from host disk capacity

    Session3TierManager mgr(cfg);
    check(mgr.ram_enabled() && mgr.ssd_enabled(), "32-sess: RAM and SSD tiers enabled");
    const std::string tel = mgr.telemetry_info_line();
    check(tel.find("INFO session_3tier_spill=1") != std::string::npos &&
          tel.find("ssd_max_files=64") != std::string::npos,
          "32-sess: zero-env telemetry banner format");

    // 1. Park 32 distinct sessions sequentially (slot 0..3 in RAM, then 28 evictions cascade to SSD!)
    std::vector<SessionPayload> golden;
    golden.reserve(32);
    for (int s = 0; s < 32; ++s) {
        SessionPayload orig = make_session(s, mkey, gkey, kvfmt, 64, 4096, 1024);
        golden.push_back(orig);
        const auto outcome = mgr.park(std::move(orig));
        check(outcome == Session3TierManager::ParkOutcome::ParkedRam, "32-sess: park lands in RAM");
    }

    const auto st_after_park = mgr.stats();
    check(st_after_park.ram_entries == 4, "32-sess: RAM holds exactly 4 MRU sessions");
    check(st_after_park.ram_evict_to_ssd == 28, "32-sess: 28 RAM evictions cascaded to SSD (0 dropped!)");
    check(st_after_park.ram_evict_dropped == 0, "32-sess: 0 dropped evictions");
    check(st_after_park.ssd_entries == 28, "32-sess: 28 sessions indexed on SSD");

    // 2. Restore ALL 32 sessions in reverse/interleaved order and prove 100% bit-exact KV/SWA/heat/meta!
    int ram_hits = 0, ssd_hits = 0;
    for (int s = 0; s < 32; ++s) {
        std::vector<int32_t> prompt = golden[static_cast<std::size_t>(s)].ids;
        prompt.push_back(99999);  // new follow-up token
        const auto m = mgr.find_best(mkey, gkey, kvfmt, prompt, {}, 4, 0);
        check(m.tier != Session3TierManager::Tier::None && m.matched_tokens == 64,
              "32-sess: every one of 32 sessions found with exact 64-token match");
        SessionPayload restored;
        if (m.tier == Session3TierManager::Tier::Ram) {
            const auto* p = mgr.restore_ram(m.ram_id);
            check(p != nullptr, "32-sess: RAM restore non-null");
            if (p) restored = *p;
            ++ram_hits;
        } else {
            check(mgr.restore_ssd(m.ssd_path, mkey, gkey, kvfmt, restored), "32-sess: SSD restore verified");
            ++ssd_hits;
        }
        const auto& exp = golden[static_cast<std::size_t>(s)];
        check(restored.ids == exp.ids && restored.rows == exp.rows &&
              restored.rings == exp.rings && restored.heat == exp.heat && restored.meta == exp.meta,
              "32-sess: 100% bit-exact KV/SWA/heat/meta restored");
    }
    check(ssd_hits >= 28 && ram_hits + ssd_hits == 32, "32-sess: all 32 restored across RAM+SSD");
    check(mgr.stats().ssd_restores >= 28 && mgr.stats().ssd_promote_to_ram >= 28,
          "32-sess: SSD restores promoted back to Tier-2 RAM");

    // 3. Cross-restart adoption: a fresh Session3TierManager on the same folder recovers spilled sessions!
    Session3TierManager restarted(cfg);
    std::vector<int32_t> q0 = golden[0].ids;
    q0.push_back(77777);
    const auto mr = restarted.find_best(mkey, gkey, kvfmt, q0, {}, 4, 0);
    check(mr.tier == Session3TierManager::Tier::Ssd && mr.matched_tokens == 64,
          "32-sess: fresh process adopts SSD sessions across restart");
    SessionPayload r0;
    check(restarted.restore_ssd(mr.ssd_path, mkey, gkey, kvfmt, r0) && r0.rows == golden[0].rows && r0.heat == golden[0].heat,
          "32-sess: cross-restart restored payload bit-exact");
}

void test_subagent_protection_and_oversized_direct_spill() {
    using namespace strata::hy4_flash;
    DirGuard dg{make_temp_dir("subagent")};
    const uint64_t mkey = session_hash_string("hy41-subagent");
    const uint64_t gkey = session_hash_string("geom-subagent");
    const uint32_t kvfmt = 2;

    // Tiny RAM budget: holds 2 small sessions, cannot hold an oversized 1 MiB session.
    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = 256u << 10;  // 256 KiB RAM
    cfg.ram_max_slots = 2;
    cfg.ssd_dir = dg.path.string();
    cfg.ssd_max_bytes = 32ull << 20;
    cfg.ssd_max_files = 16;
    cfg.ssd_min_free_bytes = 0;

    Session3TierManager mgr(cfg);
    SessionPayload main_chat = make_session(1, mkey, gkey, kvfmt, 64, 4096, 1024);
    SessionPayload side_chat = make_session(2, mkey, gkey, kvfmt, 64, 4096, 1024);
    check(mgr.park(SessionPayload(main_chat)) == Session3TierManager::ParkOutcome::ParkedRam,
          "subagent: main chat parked in RAM");
    check(mgr.park(SessionPayload(side_chat)) == Session3TierManager::ParkOutcome::ParkedRam,
          "subagent: side chat parked in RAM");

    // Main chat is now LRU (oldest), side_chat is MRU.
    // Find main_chat as donor and protect its ram_id while parking a sub-agent prompt!
    std::vector<int32_t> q_main = main_chat.ids;
    q_main.push_back(42);
    const auto m_main = mgr.find_best(mkey, gkey, kvfmt, q_main, {}, 4, 0);
    check(m_main.tier == Session3TierManager::Tier::Ram && m_main.ram_id != 0,
          "subagent: main chat found in RAM");

    SessionPayload sub_prompt = make_session(3, mkey, gkey, kvfmt, 32, 2048, 1024);
    check(mgr.park(std::move(sub_prompt), m_main.ram_id) == Session3TierManager::ParkOutcome::ParkedRam,
          "subagent: sub-agent parks while protecting main chat");
    // Side chat (not main chat!) must have been evicted to SSD, while main chat stayed in RAM!
    const auto* still_in_ram = mgr.restore_ram(m_main.ram_id);
    check(still_in_ram != nullptr && still_in_ram->ids == main_chat.ids,
          "subagent: protected main chat stays resident in RAM (copy-on-restore)");
    check(mgr.stats().ram_evict_to_ssd == 1, "subagent: unprotected side chat cascaded to SSD");

    // Oversized session (> 256 KiB RAM budget) spills directly to Tier-3 SSD without losing context!
    SessionPayload huge_chat = make_session(9, mkey, gkey, kvfmt, 128, 512u << 10, 4096);
    check(mgr.park(SessionPayload(huge_chat)) == Session3TierManager::ParkOutcome::SpilledDirectSsd,
          "subagent: oversized chat spills directly to Tier-3 SSD");
    check(mgr.stats().ssd_direct_parks == 1, "subagent: ssd_direct_parks incremented");

    std::vector<int32_t> q_huge = huge_chat.ids;
    q_huge.push_back(55);
    const auto m_huge = mgr.find_best(mkey, gkey, kvfmt, q_huge, {}, 4, 0);
    check(m_huge.tier == Session3TierManager::Tier::Ssd && m_huge.matched_tokens == 128,
          "subagent: oversized chat found on Tier-3 SSD");
    SessionPayload restored_huge;
    check(mgr.restore_ssd(m_huge.ssd_path, mkey, gkey, kvfmt, restored_huge) &&
          restored_huge.rows == huge_chat.rows,
          "subagent: oversized chat restored bit-exact from SSD");
}

void test_vision_image_spans_and_distinct_same_token_images() {
    using namespace strata::hy4_flash;
    DirGuard dg{make_temp_dir("vision")};
    const uint64_t mkey = session_hash_string("hy41-vision");
    const uint64_t gkey = session_hash_string("geom-vision");
    const uint32_t kvfmt = 2;

    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = 0;  // force direct SSD path to exercise STHY4PK2 vision persistence
    cfg.ram_max_slots = 0;
    cfg.ssd_dir = dg.path.string();
    cfg.ssd_max_bytes = 32ull << 20;
    cfg.ssd_max_files = 16;
    cfg.ssd_min_free_bytes = 0;

    Session3TierManager mgr(cfg);
    // Two vision sessions with IDENTICAL token IDs (including image pads at [12..24)),
    // but DIFFERENT image content hashes! Must NOT overwrite each other on SSD!
    std::vector<int32_t> shared_toks(48, 0);
    for (int i = 0; i < 48; ++i) shared_toks[static_cast<std::size_t>(i)] = (i >= 12 && i < 24) ? 120120 : (500 + i);

    SessionPayload vis_cat = make_session(10, mkey, gkey, kvfmt, 48, 2048, 512,
                                          {{12, 12, 0xCAFEBABE11111111ULL}});
    vis_cat.ids = shared_toks;
    SessionPayload vis_dog = make_session(20, mkey, gkey, kvfmt, 48, 2048, 512,
                                          {{12, 12, 0xDEADBEEF22222222ULL}});
    vis_dog.ids = shared_toks;

    check(mgr.park(SessionPayload(vis_cat)) == Session3TierManager::ParkOutcome::SpilledDirectSsd,
          "vision: cat session spilled to SSD");
    check(mgr.park(SessionPayload(vis_dog)) == Session3TierManager::ParkOutcome::SpilledDirectSsd,
          "vision: dog session spilled to SSD");
    check(mgr.ssd_entry_count() == 2, "vision: same-token different-image sessions do not collide on filename");

    // Matching cat image restores full 48 tokens with cat's KV rows!
    std::vector<int32_t> q_vis = shared_toks;
    q_vis.push_back(888);
    const auto m_cat = mgr.find_best(mkey, gkey, kvfmt, q_vis, {{12, 12, 0xCAFEBABE11111111ULL}}, 4, 0);
    check(m_cat.tier == Session3TierManager::Tier::Ssd && m_cat.matched_tokens == 48,
          "vision: matching cat image hash restores full 48 tokens from SSD");
    SessionPayload r_cat;
    check(mgr.restore_ssd(m_cat.ssd_path, mkey, gkey, kvfmt, r_cat) &&
          r_cat.rows == vis_cat.rows && r_cat.image_spans == vis_cat.image_spans,
          "vision: cat KV + image spans bit-exact");

    // Matching dog image restores full 48 tokens with dog's KV rows!
    const auto m_dog = mgr.find_best(mkey, gkey, kvfmt, q_vis, {{12, 12, 0xDEADBEEF22222222ULL}}, 4, 0);
    check(m_dog.tier == Session3TierManager::Tier::Ssd && m_dog.matched_tokens == 48,
          "vision: matching dog image hash restores full 48 tokens from SSD");
    SessionPayload r_dog;
    check(mgr.restore_ssd(m_dog.ssd_path, mkey, gkey, kvfmt, r_dog) && r_dog.rows == vis_dog.rows,
          "vision: dog KV bit-exact");

    // Unknown 3rd image hash at position 12 MUST clamp reuse strictly BEFORE pos 12 (aligned=12, NEVER past image)!
    const auto m_other = mgr.find_best(mkey, gkey, kvfmt, q_vis, {{12, 12, 0x9999999999999999ULL}}, 4, 0);
    check(m_other.matched_tokens == 12,
          "vision: mismatched same-size image clamps prefix safely before image start (12 tokens, not 48)");
}

void test_v1_backcompat_corruption_and_stale_tmp_cleanup() {
    using namespace strata::hy4_flash;
    namespace fs = std::filesystem;
    DirGuard dg{make_temp_dir("corrupt")};
    const uint64_t mkey = session_hash_string("hy41-corrupt");
    const uint64_t gkey = session_hash_string("geom-corrupt");
    const uint32_t kvfmt = 1;

    // 1. Create a stale .stpark.tmp.* file -> SessionDiskStore constructor must clean it up!
    const fs::path stale_tmp = dg.path / "hy4sess_0000_0000_8.stpark.tmp.9999.0";
    {
        std::ofstream f(stale_tmp, std::ios::binary);
        f << "partial torn write";
    }
    const fs::path unrelated = dg.path / "keep_me.txt";
    {
        std::ofstream f(unrelated, std::ios::binary);
        f << "unrelated file";
    }
    SessionDiskStore store(dg.path.string(), 32ull << 20, 8, 0);
    check(!fs::exists(stale_tmp), "crash: stale .stpark.tmp.* cleaned on startup");
    check(fs::exists(unrelated), "crash: unrelated files untouched on startup");

    // 2. Write a genuine legacy STHY4PK1 (v1) file and prove v2 reader loads it bit-exact!
    const fs::path v1_path = dg.path / "legacy_v1.stpark";
    const std::vector<int32_t> v1_ids = {10, 20, 30, 40, 50, 60, 70, 80};
    const std::vector<uint8_t> v1_rows = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<uint8_t> v1_rings = {9, 10, 11, 12};
    const std::vector<uint16_t> v1_heat = {100, 200, 300, 400};
    {
        SessionDiskHeader h1{};
        h1.version = 1;
        h1.kv_format = kvfmt;
        h1.model_key = mkey;
        h1.geometry_key = gkey;
        h1.n_tokens = static_cast<uint32_t>(v1_ids.size());
        h1.ring_min_pos = 0;
        h1.rows_bytes = v1_rows.size();
        h1.rings_bytes = v1_rings.size();
        h1.heat_bytes = v1_heat.size() * sizeof(uint16_t);
        uint64_t ph = session_fnv1a_init();
        ph = session_fnv1a_update(ph, v1_ids.data(), v1_ids.size() * sizeof(int32_t));
        ph = session_fnv1a_update(ph, v1_rows.data(), v1_rows.size());
        ph = session_fnv1a_update(ph, v1_rings.data(), v1_rings.size());
        ph = session_fnv1a_update(ph, v1_heat.data(), v1_heat.size() * sizeof(uint16_t));
        h1.payload_hash = ph;
        h1.header_hash = session_header_checksum(h1);
        std::ofstream f(v1_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&h1), sizeof(h1));
        f.write(reinterpret_cast<const char*>(v1_ids.data()), static_cast<std::streamsize>(v1_ids.size() * 4));
        f.write(reinterpret_cast<const char*>(v1_rows.data()), static_cast<std::streamsize>(v1_rows.size()));
        f.write(reinterpret_cast<const char*>(v1_rings.data()), static_cast<std::streamsize>(v1_rings.size()));
        f.write(reinterpret_cast<const char*>(v1_heat.data()), static_cast<std::streamsize>(v1_heat.size() * 2));
    }
    SessionDiskRecord loaded_v1;
    check(SessionDiskStore::load_verified(v1_path, mkey, gkey, kvfmt, loaded_v1) &&
          loaded_v1.ids == v1_ids && loaded_v1.rows == v1_rows &&
          loaded_v1.rings == v1_rings && loaded_v1.heat == v1_heat,
          "backcompat: legacy STHY4PK1 v1 file loads bit-exact");

    // 3. Save STHY4PK2 v2 file, verify header magic, then test every corruption & mismatch mode!
    SessionDiskRecord rec = make_session(5, mkey, gkey, kvfmt, 16, 256, 64).to_disk_record();
    std::string v2_str;
    check(store.save(rec, &v2_str) && !v2_str.empty(), "v2: atomic save succeeds");
    {
        char magic[8] = {};
        std::ifstream f(v2_str, std::ios::binary);
        f.read(magic, 8);
        check(std::memcmp(magic, "STHY4PK2", 8) == 0, "v2: writes STHY4PK2 magic");
    }

    SessionDiskRecord tmp_rec;
    check(!SessionDiskStore::load_verified(v2_str, mkey ^ 1ull, gkey, kvfmt, tmp_rec),
          "corrupt: rejects wrong model_key");
    check(!SessionDiskStore::load_verified(v2_str, mkey, gkey ^ 1ull, kvfmt, tmp_rec),
          "corrupt: rejects wrong geometry_key");
    check(!SessionDiskStore::load_verified(v2_str, mkey, gkey, kvfmt + 1, tmp_rec),
          "corrupt: rejects wrong kv_format");

    // Flipped header bit (byte 20 inside model_key) -> rejected by header_hash
    const fs::path bad_hdr = dg.path / "bad_hdr.stpark";
    fs::copy_file(v2_str, bad_hdr);
    {
        std::fstream f(bad_hdr, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(20); char b = 0; f.read(&b, 1); b ^= 0x80; f.seekp(20); f.write(&b, 1);
    }
    check(!SessionDiskStore::load_verified(bad_hdr, mkey, gkey, kvfmt, tmp_rec),
          "corrupt: rejects flipped header bit");

    // Flipped payload bit (last byte) -> rejected by payload_hash
    const fs::path bad_pay = dg.path / "bad_pay.stpark";
    fs::copy_file(v2_str, bad_pay);
    {
        std::fstream f(bad_pay, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(-1, std::ios::end); char b = 0; f.read(&b, 1); b ^= 0x01; f.seekp(-1, std::ios::end); f.write(&b, 1);
    }
    check(!SessionDiskStore::load_verified(bad_pay, mkey, gkey, kvfmt, tmp_rec),
          "corrupt: rejects flipped payload bit");

    // Truncated file -> rejected cleanly
    const fs::path trunc_f = dg.path / "trunc.stpark";
    fs::copy_file(v2_str, trunc_f);
    fs::resize_file(trunc_f, 40);
    check(!SessionDiskStore::load_verified(trunc_f, mkey, gkey, kvfmt, tmp_rec),
          "corrupt: rejects truncated file");
}

void test_disk_floor_and_lru_eviction() {
    using namespace strata::hy4_flash;
    DirGuard dg{make_temp_dir("floor")};
    const uint64_t mkey = session_hash_string("hy41-floor");
    const uint64_t gkey = session_hash_string("geom-floor");
    const uint32_t kvfmt = 2;

    // 1. Free-space floor guard (>= 4 GiB floor): simulate volume with 3.5 GiB free -> MUST reject!
    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = 0;
    cfg.ram_max_slots = 0;
    cfg.ssd_dir = dg.path.string();
    cfg.ssd_max_bytes = 32ull << 30;
    cfg.ssd_max_files = 4;
    cfg.ssd_min_free_bytes = SessionDiskStore::kDefaultMinFreeBytes;  // 4 GiB

    Session3TierManager mgr(cfg);
    uint64_t sim_free = (3ull << 30) + (512ull << 20);  // 3.5 GiB < 4 GiB floor
    mgr.ssd_store_mut().set_free_space_probe([&](const std::string&, uint64_t& out) {
        out = sim_free;
        return true;
    });
    check(mgr.park(make_session(1, mkey, gkey, kvfmt, 32, 8192, 1024)) == Session3TierManager::ParkOutcome::Skipped,
          "floor: refuses SSD spill when free space < 4 GiB floor");
    check(mgr.stats().ssd_floor_rejects == 1, "floor: ssd_floor_rejects counter incremented");

    // Raise simulated free space to 10 GiB -> spills succeed and max_files=4 LRU evicts oldest cleanly!
    sim_free = 10ull << 30;
    for (int s = 0; s < 7; ++s) {
        check(mgr.park(make_session(s, mkey, gkey, kvfmt, 32, 8192, 1024)) ==
                  Session3TierManager::ParkOutcome::SpilledDirectSsd,
              "lru: SSD spill succeeds above 4 GiB floor");
    }
    check(mgr.ssd_entry_count() == 4, "lru: SSD strictly respects max_files=4 cap");
    check(mgr.stats().ssd_evictions == 3, "lru: 3 oldest SSD sessions evicted");

    // Sessions 0,1,2 were evicted; sessions 3,4,5,6 must all still exist!
    for (int s = 0; s < 7; ++s) {
        auto p = make_session(s, mkey, gkey, kvfmt, 32, 8192, 1024);
        std::vector<int32_t> q = p.ids;
        q.push_back(77);
        const auto m = mgr.find_best(mkey, gkey, kvfmt, q, {}, 4, 0);
        if (s < 3) {
            check(m.matched_tokens < 32, "lru: evicted old session gone from SSD");
        } else {
            check(m.tier == Session3TierManager::Tier::Ssd && m.matched_tokens == 32,
                  "lru: recent session retained on SSD");
        }
    }
}

// ============================================================================
// Stage-1 Adapter Compile + Functional Round-Trip Tests (HIP, SYCL, Metal)
// ============================================================================

struct MockHipRunner {
    struct Cfg {
        int n_layers = 4;
        int window = 512;
        std::vector<bool> is_swa = {true, false, true, false};  // 2 SWA + 2 sparse
    } c;
    int ring = 576;
    bool kv_q8 = true;
    int max_ctx = 1024;
    std::vector<std::vector<uint8_t>> kcache_buf, ivg_buf, pooled_buf;
    std::vector<void*> kcache;

    MockHipRunner() {
        kcache_buf.resize(4);
        ivg_buf.resize(4);
        pooled_buf.resize(4);
        kcache.resize(4, nullptr);
        for (int l = 0; l < 4; ++l) {
            kcache_buf[l].resize(static_cast<std::size_t>(c.is_swa[l] ? ring : max_ctx) * sparse_kv_row_bytes(), 0);
            kcache[l] = kcache_buf[l].data();
            if (!c.is_swa[l]) {
                ivg_buf[l].resize(static_cast<std::size_t>(max_ctx) * 512, 0);
                pooled_buf[l].resize(static_cast<std::size_t>(max_ctx / 4 + 1) * 256, 0);
            }
        }
    }
    std::size_t sparse_kv_row_bytes() const { return kv_q8 ? 672u : 1152u; }
    bool kv_ensure(int need) { return need <= max_ctx; }
    void sparse_kv_read_host(int l, void* dst, std::size_t bytes) const { std::memcpy(dst, kcache_buf[l].data(), bytes); }
    void sparse_ivg_read_host(int l, void* dst, std::size_t bytes) const { std::memcpy(dst, ivg_buf[l].data(), bytes); }
    void sparse_pooled_read_host(int l, void* dst, std::size_t bytes) const { std::memcpy(dst, pooled_buf[l].data(), bytes); }
    void sparse_kv_write_from_host(int l, const void* src, int n) {
        std::memcpy(kcache_buf[l].data(), src, static_cast<std::size_t>(n) * sparse_kv_row_bytes());
    }
    void sparse_ivg_write_from_host(int l, const void* src, int n) {
        std::memcpy(ivg_buf[l].data(), src, static_cast<std::size_t>(n) * 512);
    }
    void sparse_pooled_write_from_host(int l, const void* src, int n_grp) {
        std::memcpy(pooled_buf[l].data(), src, static_cast<std::size_t>(n_grp) * 256);
    }
    void fill_pattern(uint8_t seed) {
        for (int l = 0; l < 4; ++l) {
            for (std::size_t i = 0; i < kcache_buf[l].size(); ++i) kcache_buf[l][i] = static_cast<uint8_t>((seed + l * 17 + i) & 0xFF);
            for (std::size_t i = 0; i < ivg_buf[l].size(); ++i) ivg_buf[l][i] = static_cast<uint8_t>((seed + l * 29 + i) & 0xFF);
            for (std::size_t i = 0; i < pooled_buf[l].size(); ++i) pooled_buf[l][i] = static_cast<uint8_t>((seed + l * 43 + i) & 0xFF);
        }
    }
};

void test_hip_stage1_adapter() {
    DirGuard dg{make_temp_dir("hip3t")};
    MockHipRunner r;
    hy4::ConvCache3Tier cc;
    check(cc.init(r, dg.path.string(), 1.0, 16, 4.0, 2, 16, "hy41-hip-test.gguf", 0),
          "HIP adapter: init 3-tier succeeded");

    // Park 4 sessions with ram_slots=2 -> 2 cascade to SSD!
    std::vector<std::vector<int32_t>> keys_list;
    for (int s = 0; s < 4; ++s) {
        r.fill_pattern(static_cast<uint8_t>(10 + s * 20));
        std::vector<int32_t> k(32);
        for (int t = 0; t < 32; ++t) k[static_cast<std::size_t>(t)] = (t < 4) ? t : (500 + s * 100 + t);
        keys_list.push_back(k);
        check(cc.park(r, k, 32), "HIP adapter: park succeeded");
    }
    check(cc.stats().ram_evict_to_ssd == 2, "HIP adapter: 2 RAM evictions cascaded to SSD");

    // Zero runner and restore session 0 (which is on SSD!) -> verify bit-exact!
    MockHipRunner expected;
    expected.fill_pattern(10);
    r.fill_pattern(0);
    std::vector<int32_t> q0 = keys_list[0];
    q0.push_back(999);
    auto pk = cc.best(q0);
    check(pk.valid() && pk.tier == strata::hy4_flash::Session3TierManager::Tier::Ssd && pk.start == 32,
          "HIP adapter: found evicted session 0 on Tier-3 SSD");
    std::string err;
    check(cc.restore(r, pk, err), "HIP adapter: SSD restore succeeded");
    check(std::memcmp(r.kcache_buf[0].data(), expected.kcache_buf[0].data(), r.kcache_buf[0].size()) == 0 &&
          std::memcmp(r.kcache_buf[1].data(), expected.kcache_buf[1].data(), 32 * r.sparse_kv_row_bytes()) == 0 &&
          std::memcmp(r.ivg_buf[1].data(), expected.ivg_buf[1].data(), 32 * 512) == 0 &&
          std::memcmp(r.pooled_buf[1].data(), expected.pooled_buf[1].data(), 9 * 256) == 0,
          "HIP adapter: restored SWA + sparse KV + ivg + pooled 100% bit-exact");
}

struct MockSyclRunner {
    struct Cfg {
        int n_layers = 4;
        int window = 512;
        std::vector<bool> is_swa = {true, false, true, false};
    } c;
    int ring = 576;
    int iring = 16;
    int kv_fmt = 1;  // Q8_0 (672 B/slot)
    int max_ctx = 1024;
    bool kv_resident_on = true;
    int kv_resident_cells = 16;
    int last_tier_need = 0;

    std::vector<std::vector<uint8_t>> swa_buf, host_buf, res_buf, ivg_buf, pool_buf;
    std::vector<void*> kcache, kcache_host, kcache_res, ivg, pooled;

    MockSyclRunner() {
        swa_buf.resize(4); host_buf.resize(4); res_buf.resize(4); ivg_buf.resize(4); pool_buf.resize(4);
        kcache.resize(4, nullptr); kcache_host.resize(4, nullptr); kcache_res.resize(4, nullptr);
        ivg.resize(4, nullptr); pooled.resize(4, nullptr);
        for (int l = 0; l < 4; ++l) {
            if (c.is_swa[l]) {
                swa_buf[l].resize(static_cast<std::size_t>(ring) * 672, 0);
                kcache[l] = swa_buf[l].data();
            } else {
                host_buf[l].resize(static_cast<std::size_t>(max_ctx) * 672, 0);
                res_buf[l].resize(static_cast<std::size_t>(kv_resident_cells) * 672, 0);
                ivg_buf[l].resize(static_cast<std::size_t>(iring) * 512, 0);
                pool_buf[l].resize(static_cast<std::size_t>(max_ctx / 4 + 1) * 256, 0);
                kcache_host[l] = host_buf[l].data();
                kcache_res[l] = res_buf[l].data();
                kcache[l] = res_buf[l].data();
                ivg[l] = ivg_buf[l].data();
                pooled[l] = pool_buf[l].data();
            }
        }
    }
    void kv_select_tier(int need) { last_tier_need = need; }
    void fill_pattern(uint8_t seed) {
        for (int l = 0; l < 4; ++l) {
            for (std::size_t i = 0; i < swa_buf[l].size(); ++i) swa_buf[l][i] = static_cast<uint8_t>((seed + l * 11 + i) & 0xFF);
            for (std::size_t i = 0; i < host_buf[l].size(); ++i) host_buf[l][i] = static_cast<uint8_t>((seed + l * 19 + i) & 0xFF);
            for (std::size_t i = 0; i < ivg_buf[l].size(); ++i) ivg_buf[l][i] = static_cast<uint8_t>((seed + l * 23 + i) & 0xFF);
            for (std::size_t i = 0; i < pool_buf[l].size(); ++i) pool_buf[l][i] = static_cast<uint8_t>((seed + l * 31 + i) & 0xFF);
        }
    }
};

void test_sycl_stage1_adapter() {
    DirGuard dg{make_temp_dir("sycl3t")};
    MockSyclRunner r;
    hy4s::SyConvCache3Tier cc;
    check(cc.init(r, dg.path.string(), 1.0, 16, 4.0, 2, 16, "hy41-sycl-test.gguf", 0),
          "SYCL adapter: init 3-tier succeeded");

    auto copy_fn = [](void* dst, const void* src, std::size_t n) { if (n) std::memcpy(dst, src, n); };
    auto wait_fn = [] {};

    std::vector<std::vector<int32_t>> keys_list;
    for (int s = 0; s < 4; ++s) {
        r.fill_pattern(static_cast<uint8_t>(5 + s * 33));
        std::vector<int32_t> k(32);
        for (int t = 0; t < 32; ++t) k[static_cast<std::size_t>(t)] = (t < 4) ? t : (800 + s * 100 + t);
        keys_list.push_back(k);
        check(cc.park(r, k, 32, copy_fn, wait_fn), "SYCL adapter: park succeeded");
    }
    check(cc.stats().ram_evict_to_ssd == 2, "SYCL adapter: 2 RAM evictions cascaded to SSD");

    MockSyclRunner expected;
    expected.fill_pattern(5);
    r.fill_pattern(0);
    std::vector<int32_t> q0 = keys_list[0];
    q0.push_back(999);
    auto pk = cc.best(q0);
    check(pk.valid() && pk.tier == strata::hy4_flash::Session3TierManager::Tier::Ssd && pk.start == 32,
          "SYCL adapter: found evicted session 0 on Tier-3 SSD");
    std::string err;
    check(cc.restore(r, pk, copy_fn, wait_fn, err), "SYCL adapter: SSD restore succeeded");
    check(r.last_tier_need == 32, "SYCL adapter: kv_select_tier updated on --kv-resident restore");
    check(std::memcmp(r.swa_buf[0].data(), expected.swa_buf[0].data(), r.swa_buf[0].size()) == 0 &&
          std::memcmp(r.host_buf[1].data(), expected.host_buf[1].data(), 32 * 672) == 0 &&
          std::memcmp(r.res_buf[1].data(), expected.host_buf[1].data(), 16 * 672) == 0 &&
          std::memcmp(r.ivg_buf[1].data(), expected.ivg_buf[1].data(), r.ivg_buf[1].size()) == 0 &&
          std::memcmp(r.pool_buf[1].data(), expected.pool_buf[1].data(), 9 * 256) == 0,
          "SYCL adapter: restored SWA + sparse Host USM + hot VRAM window + ivg + pooled 100% bit-exact");
}

struct MockMetalForward {
    struct PrefixState {
        int32_t used = 0;
        int32_t last_tok = -1;
        uint32_t bad_reported = 0;
        std::vector<int32_t> pools_done;
        std::vector<float> last_log;
        std::vector<float> last_hid;
        std::vector<uint16_t> sparse_kv;
        std::vector<uint16_t> swa_kv;
        std::vector<uint16_t> idxc;
        std::vector<uint16_t> dense_pooled;
    };
    PrefixState live;
    int rolled_back_to = -1;

    bool checkpoint_save(PrefixState& out, int32_t n_pos) const {
        if (n_pos <= 0) return false;
        out = live;
        out.used = n_pos;
        return true;
    }
    bool checkpoint_restore(const PrefixState& in) {
        live = in;
        return true;
    }
    void rollback_swa(int keep_len) { rolled_back_to = keep_len; }
};

void test_metal_stage1_adapter() {
    DirGuard dg{make_temp_dir("metal3t")};
    strata::hy4_flash::MetalConvCache3Tier cc;
    check(cc.init("hy41-metal-test.gguf", 528, 512, 42, 4096, 512, 128,
                  dg.path.string(), 1.0, 16, 4ull << 20, 2, 16, 0),
          "Metal adapter: init 3-tier succeeded");

    MockMetalForward fw;
    std::vector<MockMetalForward::PrefixState> saved_states;
    std::vector<std::vector<int32_t>> keys_list;
    for (int s = 0; s < 4; ++s) {
        fw.live.used = 32;
        fw.live.last_tok = 400 + s;
        fw.live.bad_reported = 0;
        fw.live.pools_done = {8, 8, 8};
        fw.live.last_log = {1.5f + s, -2.25f, 3.0f};
        fw.live.last_hid = {0.25f * s, 0.5f, -0.75f};
        fw.live.sparse_kv.assign(1024, static_cast<uint16_t>(1000 + s));
        fw.live.swa_kv.assign(528, static_cast<uint16_t>(2000 + s));
        fw.live.idxc.assign(512, static_cast<uint16_t>(3000 + s));
        saved_states.push_back(fw.live);
        std::vector<int32_t> k(32);
        for (int t = 0; t < 32; ++t) k[static_cast<std::size_t>(t)] = (t < 4) ? t : (1200 + s * 100 + t);
        keys_list.push_back(k);
        check(cc.park(fw, k), "Metal adapter: park succeeded");
    }
    check(cc.stats().ram_evict_to_ssd == 2, "Metal adapter: 2 UMA RAM evictions cascaded to SSD");

    // Restore session 0 from SSD with partial match (24 of 32 tokens) -> triggers rollback_swa(24)!
    fw.live = MockMetalForward::PrefixState{};
    fw.rolled_back_to = -1;
    std::vector<int32_t> q0(keys_list[0].begin(), keys_list[0].begin() + 24);
    q0.push_back(7777);
    auto pk = cc.find_best(q0);
    check(pk.valid() && pk.tier == strata::hy4_flash::Session3TierManager::Tier::Ssd && pk.matched_tokens == 24,
          "Metal adapter: found session 0 on SSD with 24-token prefix match");
    check(cc.restore(fw, pk), "Metal adapter: SSD restore succeeded");
    check(fw.rolled_back_to == 24, "Metal adapter: rollback_swa(24) invoked on partial match");
    check(fw.live.last_tok == saved_states[0].last_tok &&
          fw.live.pools_done == saved_states[0].pools_done &&
          fw.live.last_log == saved_states[0].last_log &&
          fw.live.last_hid == saved_states[0].last_hid &&
          fw.live.sparse_kv == saved_states[0].sparse_kv &&
          fw.live.swa_kv == saved_states[0].swa_kv &&
          fw.live.idxc == saved_states[0].idxc,
          "Metal adapter: restored PrefixState 100% bit-exact");
}

void test_f2_rope_delta_session_persistence() {
    using namespace strata::hy4_flash;
    DirGuard dg{make_temp_dir("f2rope")};
    // Verify flag encoding/decoding for zero, negative, and positive deltas without changing header size (96 B).
    for (int32_t d : {0, -1, -1023, -1048576, 42, 65536}) {
        const uint32_t f0 = session_encode_flags(false, d);
        const uint32_t f1 = session_encode_flags(true, d);
        check(session_decode_rope_delta(f0) == d && (f0 & kSessionFlagHasMeta) == 0u,
              "F2 flags encode/decode exact rope_delta without meta");
        check(session_decode_rope_delta(f1) == d && (f1 & kSessionFlagHasMeta) != 0u,
              "F2 flags encode/decode exact rope_delta with meta");
    }
    check(session_encode_flags(false, 0) == 0u && session_encode_flags(true, 0) == 1u,
          "F2 flags remain 100% bit-identical to legacy v2 when rope_delta == 0");

    // Round-trip a vision session with rope_delta = -1023 through Tier-3 SSD and reload after restart.
    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = 1024;  // tiny RAM forces direct SSD spill
    cfg.ram_max_slots = 1;
    cfg.ssd_dir = dg.path.string();
    cfg.ssd_max_bytes = 16ull << 20;
    cfg.ssd_max_files = 8;
    cfg.ssd_min_free_bytes = 0;

    SessionPayload p{};
    p.kv_format = 2;
    p.model_key = 0x1122334455667788ULL;
    p.geometry_key = 0x8877665544332211ULL;
    p.ring_min_pos = 0;
    p.rope_delta = -1023;
    p.ids = {10, 20, 30, 40, 50, 60, 70, 80};
    p.image_spans = {SessionImageSpan{2, 4, 0xCAFEBABEDEADBEEFULL}};
    p.rows.assign(2048, 0x3C);
    p.rings.assign(256, 0x5A);
    p.meta = {0xAA, 0xBB, 0xCC, 0xDD};
    {
        Session3TierManager mgr(cfg);
        const auto outcome = mgr.park(SessionPayload(p));
        check(outcome == Session3TierManager::ParkOutcome::SpilledDirectSsd,
              "F2: vision session with rope_delta=-1023 spilled to SSD");
    }
    // Cold restart manager -> peek + verified restore must preserve rope_delta = -1023 AND exact meta!
    Session3TierManager mgr2(cfg);
    std::vector<int32_t> q = p.ids;
    q.push_back(999);
    const auto m = mgr2.find_best(p.model_key, p.geometry_key, p.kv_format, q, p.image_spans, 4, 0);
    check(m.tier == Session3TierManager::Tier::Ssd && m.matched_tokens == 8,
          "F2: vision session rediscovered after restart");
    SessionPayload loaded;
    check(mgr2.restore_ssd(m.ssd_path, p.model_key, p.geometry_key, p.kv_format, loaded),
          "F2: vision session verified restore succeeded");
    check(loaded.rope_delta == -1023 && loaded.meta == p.meta && loaded.image_spans == p.image_spans,
          "F2: restored vision session preserves exact rope_delta=-1023, image_spans, and meta");
}

void test_c2_same_chat_prefix_supersede() {
    using namespace strata::hy4_flash;
    DirGuard dg{make_temp_dir("c2super")};
    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = 0;
    cfg.ram_max_slots = 0;
    cfg.ssd_dir = dg.path.string();
    cfg.ssd_max_bytes = 64ull << 20;
    cfg.ssd_max_files = 16;
    cfg.ssd_min_free_bytes = 0;

    Session3TierManager mgr(cfg);
    SessionPayload p{};
    p.kv_format = 2;
    p.model_key = 0xAA01ULL;
    p.geometry_key = 0xBB02ULL;
    p.ring_min_pos = 0;
    p.rows.assign(1024, 0x11);
    p.rings.assign(128, 0x22);

    // Save 3 successive turns of the SAME chat (prefix grows 8 -> 12 -> 16).
    p.ids = {1, 2, 3, 4, 5, 6, 7, 8};
    check(mgr.park_ssd_direct(p), "C2: turn 1 saved");
    p.ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    check(mgr.park_ssd_direct(p), "C2: turn 2 saved");
    p.ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    check(mgr.park_ssd_direct(p), "C2: turn 3 saved");

    // A separate unrelated chat must NOT be deleted!
    SessionPayload other = p;
    other.ids = {99, 98, 97, 96, 95, 94, 93, 92};
    check(mgr.park_ssd_direct(other), "C2: unrelated chat saved");

    int stpark_files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dg.path)) {
        if (entry.path().extension() == ".stpark") ++stpark_files;
    }
    check(mgr.ssd_entry_count() == 2 && stpark_files == 2,
          "C2: superseded turns of the same chat were replaced (2 files total: latest chat A + chat B, not 4)");
}

void test_zero_copy_shared_and_deferred_evict_rescue() {
    using namespace strata::hy4_flash;
    DirGuard dg{make_temp_dir("zcopy")};
    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = 200u << 10;
    cfg.ram_max_slots = 1;
    cfg.ssd_dir = dg.path.string();
    cfg.ssd_max_bytes = 16ull << 20;
    cfg.ssd_max_files = 16;
    cfg.ssd_min_free_bytes = 0;

    Session3TierManager mgr(cfg);
    auto make_payload = [](int base_tok, uint8_t fill) {
        SessionPayload p{};
        p.kv_format = 2; p.model_key = 0xAA11ULL; p.geometry_key = 0xBB22ULL;
        for (int i = 0; i < 16; ++i) p.ids.push_back(base_tok + i);
        p.rows.assign(64u << 10, fill);
        p.rings.assign(4u << 10, static_cast<uint8_t>(fill ^ 0x55));
        return p;
    };

    // 1. Park A in RAM, verify zero-copy shared_ptr identity across repeated restores.
    Session3TierManager::DeferredSpillList evicts;
    std::pair<uint64_t, std::shared_ptr<const SessionPayload>> direct;
    check(mgr.park_defer_evicts(make_payload(100, 0x31), 0, nullptr, evicts, direct) ==
          Session3TierManager::ParkOutcome::ParkedRam && evicts.empty() && !direct.second,
          "ZCopy: A parked in RAM with no evictions");
    auto m_a = mgr.find_best(0xAA11ULL, 0xBB22ULL, 2, {100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,999}, {}, 1, 0);
    auto sp1 = mgr.restore_ram_shared(m_a.ram_id);
    auto sp2 = mgr.restore_ram_shared(m_a.ram_id);
    check(sp1 && sp2 && sp1.get() == sp2.get(), "ZCopy: restore_ram_shared returns identical shared_ptr without copying");

    // 2. Park B in RAM (1-slot budget) -> A is deferred to inflight_ram_ (0 synchronous SSD write!).
    check(mgr.park_defer_evicts(make_payload(200, 0x62), 0, nullptr, evicts, direct) ==
          Session3TierManager::ParkOutcome::ParkedRam && evicts.size() == 1 && mgr.inflight_ram_count() == 1,
          "ZCopy: B evicted A to deferred in-flight queue");
    check(mgr.ssd_entry_count() == 0, "ZCopy: no synchronous SSD write during foreground park_defer_evicts");

    // 3. Immediate reread of A rescues clean DRAM copy from inflight_ram_ (0 disk I/O!).
    auto m_rescue = mgr.find_best(0xAA11ULL, 0xBB22ULL, 2, {100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,999}, {}, 1, 0);
    check(m_rescue.tier == Session3TierManager::Tier::Ram && m_rescue.matched_tokens == 16,
          "ZCopy: find_best rescues in-flight evicted entry from clean DRAM");
    auto sp_rescue = mgr.restore_ram_shared(m_rescue.ram_id);
    check(sp_rescue && sp_rescue.get() == sp1.get(), "ZCopy: DRAM rescue shares exact same payload pointer");

    // 4. Execute unlocked 3-phase SSD write for A, commit, verify inflight cleared and SSD restore shares pointer on RAM promote.
    check(mgr.prepare_ssd_write(*evicts[0].second), "ZCopy: phase 1 prepare_ssd_write");
    std::string out_path; bool floor_rej = false; std::vector<std::filesystem::path> fs_ev;
    check(mgr.execute_ssd_write(*evicts[0].second, out_path, floor_rej, fs_ev), "ZCopy: phase 2 unlocked execute_ssd_write");
    check(mgr.commit_ssd_write(*evicts[0].second, true, out_path, floor_rej, fs_ev, false, true, evicts[0].first),
          "ZCopy: phase 3 commit_ssd_write");
    check(mgr.inflight_ram_count() == 0 && mgr.ssd_entry_count() == 1 && mgr.stats().ram_evict_to_ssd == 1,
          "ZCopy: inflight cleared and A persisted to SSD");

    // 5. Restore A from SSD with shared promotion -> promoted RAM slot shares exact pointer with returned handle!
    std::shared_ptr<const SessionPayload> from_ssd;
    check(mgr.restore_ssd_shared(out_path, 0xAA11ULL, 0xBB22ULL, 2, from_ssd), "ZCopy: restore_ssd_shared ok");
    auto m_prom = mgr.find_best(0xAA11ULL, 0xBB22ULL, 2, {100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,999}, {}, 1, 0);
    auto sp_prom = mgr.restore_ram_shared(m_prom.ram_id);
    check(from_ssd && sp_prom && from_ssd.get() == sp_prom.get() && from_ssd->rows == sp1->rows,
          "ZCopy: SSD->RAM promotion shares exact shared_ptr with 0 byte copy and bit-exact payload");
}

void test_slow_ssd_barrier_throttles_urgent_queue_and_accounts_memory() {
    using namespace strata::hy4_flash;
    DirGuard dg{make_temp_dir("barrier32")};
    const uint64_t mkey = session_hash_string("hy41-slow-ssd-barrier");
    const uint64_t gkey = session_hash_string("geom-slow-ssd-barrier");
    const uint32_t kvfmt = 2;

    // Reproduce 192 KiB RAM budget + 1 RAM slot with 32 distinct ~131 KiB payloads under a slow SSD barrier.
    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = 192u << 10;
    cfg.ram_max_slots = 1;
    cfg.ssd_dir = dg.path.string();
    cfg.ssd_max_bytes = 64ull << 20;
    cfg.ssd_max_files = 64;
    cfg.ssd_min_free_bytes = 0;

    std::mutex tier_mu;
    Session3TierManager mgr(cfg);
    AsyncSessionSpillWriter writer(tier_mu, mgr);

    std::mutex bar_mu;
    std::condition_variable bar_cv;
    bool hold_first = true;
    bool first_arrived = false;
    int hook_calls = 0;

    writer.set_before_execute_hook([&](const SessionPayload&, uint64_t) {
        std::unique_lock<std::mutex> lk(bar_mu);
        ++hook_calls;
        if (hook_calls == 1) {
            first_arrived = true;
            bar_cv.notify_all();
            bar_cv.wait(lk, [&] { return !hold_first; });
        }
    });
    writer.start(cfg.ram_budget_bytes, /*debounce_ms=*/0);

    std::vector<SessionPayload> golden;
    golden.reserve(32);
    for (int s = 0; s < 32; ++s) {
        // 64*4 (ids) + 88832 (rows) + 0 (rings) + 20992*2 (heat) + 64 (meta) = 131,136 bytes.
        SessionPayload p = make_session(s, mkey, gkey, kvfmt, 64, 88832, 0);
        p.meta.assign(64, static_cast<uint8_t>(s ^ 0xA5));
        golden.push_back(std::move(p));
    }
    const std::size_t payload_sz = golden[0].memory_bytes();
    check(payload_sz == 131136u, "Barrier32: payload size matches 131,136-byte repro");

    std::atomic<int> parked_count{0};
    std::atomic<int> producer_park_errors{0};
    std::atomic<std::size_t> peak_inflight_count{0};
    std::atomic<std::size_t> peak_pending_bytes{0};
    std::atomic<bool> producer_entered_third_wait{false};

    std::thread producer([&] {
        for (int s = 0; s < 32; ++s) {
            std::size_t resident_now = 0;
            {
                std::lock_guard<std::mutex> lk(tier_mu);
                resident_now = mgr.ram_resident_bytes();
            }
            if (s == 2) producer_entered_third_wait.store(true, std::memory_order_release);
            writer.wait_for_write_budget(payload_sz, resident_now);

            Session3TierManager::DeferredSpillList evicts;
            std::pair<uint64_t, std::shared_ptr<const SessionPayload>> direct;
            {
                std::lock_guard<std::mutex> lk(tier_mu);
                const auto outcome = mgr.park_defer_evicts(SessionPayload(golden[static_cast<std::size_t>(s)]),
                                                           0, nullptr, evicts, direct);
                if (outcome != Session3TierManager::ParkOutcome::ParkedRam) {
                    producer_park_errors.fetch_add(1, std::memory_order_relaxed);
                }
                const std::size_t inf_cnt = mgr.inflight_ram_count();
                std::size_t prev = peak_inflight_count.load(std::memory_order_relaxed);
                while (inf_cnt > prev && !peak_inflight_count.compare_exchange_weak(prev, inf_cnt)) {}
            }
            writer.enqueue_urgent(evicts, &direct);
            const std::size_t pend = writer.pending_write_bytes();
            std::size_t prev_p = peak_pending_bytes.load(std::memory_order_relaxed);
            while (pend > prev_p && !peak_pending_bytes.compare_exchange_weak(prev_p, pend)) {}
            parked_count.store(s + 1, std::memory_order_release);
        }
    });

    // Wait until writer holds job 0 behind the barrier and producer is deterministically blocked
    // inside wait_for_write_budget() before parking payload 2 (no sleep/deadline races under TSan/CI).
    {
        std::unique_lock<std::mutex> lk(bar_mu);
        bar_cv.wait(lk, [&] { return first_arrived; });
    }
    writer.wait_until_producer_blocked();

    {
        std::lock_guard<std::mutex> lk(tier_mu);
        check(producer_entered_third_wait.load(std::memory_order_acquire) &&
                  parked_count.load(std::memory_order_acquire) == 2,
              "Barrier32: producer throttled at 2 parked sessions while writer is blocked");
        check(mgr.inflight_ram_count() == 1 && mgr.inflight_ram_bytes() == payload_sz,
              "Barrier32: inflight_ram strictly bounded to 1 live write payload");
        check(mgr.ram_resident_bytes() == payload_sz && mgr.ram_used_bytes() == 2 * payload_sz &&
              mgr.stats().ram_bytes_used == 2 * payload_sz && mgr.stats().inflight_ram_bytes == payload_sz,
              "Barrier32: ram_used_bytes() truthfully accounts for both resident and in-flight write payloads");
        check(writer.pending_write_bytes() == payload_sz && writer.urgent_queue_size() == 0,
              "Barrier32: urgent queue did not accumulate behind stalled writer");
    }

    // Release barrier -> all remaining 30 parks throttle cleanly as writes commit, then flush and verify reopen!
    {
        std::lock_guard<std::mutex> lk(bar_mu);
        hold_first = false;
    }
    bar_cv.notify_all();
    producer.join();
    writer.flush();
    writer.stop();

    check(producer_park_errors.load() == 0, "Barrier32: all 32 producer parks landed in RAM");

    check(peak_inflight_count.load() <= 1 && peak_pending_bytes.load() <= payload_sz,
          "Barrier32: peak in-flight count <= 1 and peak pending bytes <= 1 payload across all 32 parks");
    check(mgr.inflight_ram_count() == 0 && mgr.inflight_ram_bytes() == 0 &&
          mgr.ram_used_bytes() == payload_sz && mgr.ssd_entry_count() == 31,
          "Barrier32: drained cleanly with 31 committed SSD entries and 1 resident RAM entry");

    // Reopen a fresh Session3TierManager on the same directory and verify all 31 spilled payloads byte-for-byte!
    Session3TierManager reopened(cfg);
    int recovered = 0;
    for (int s = 0; s < 31; ++s) {
        std::vector<int32_t> q = golden[static_cast<std::size_t>(s)].ids;
        q.push_back(999999);
        const auto m = reopened.find_best(mkey, gkey, kvfmt, q, {}, 4, 0);
        SessionPayload out;
        if (m.tier == Session3TierManager::Tier::Ssd && m.matched_tokens == 64 &&
            reopened.restore_ssd(m.ssd_path, mkey, gkey, kvfmt, out) &&
            out.ids == golden[static_cast<std::size_t>(s)].ids &&
            out.rows == golden[static_cast<std::size_t>(s)].rows &&
            out.heat == golden[static_cast<std::size_t>(s)].heat &&
            out.meta == golden[static_cast<std::size_t>(s)].meta) {
            ++recovered;
        }
    }
    check(recovered == 31, "Barrier32: reopened directory recovered all 31 spilled payloads byte-for-byte");

    // Direct park_defer_evicts caller without draining must also cap inflight_ram_ and keep ram_used_bytes truthful.
    DirGuard dg2{make_temp_dir("capdirect32")};
    cfg.ssd_dir = dg2.path.string();
    Session3TierManager mgr2(cfg);
    Session3TierManager::DeferredSpillList deferred;
    for (int s = 0; s < 32; ++s) {
        std::pair<uint64_t, std::shared_ptr<const SessionPayload>> direct;
        const auto out = mgr2.park_defer_evicts(SessionPayload(golden[static_cast<std::size_t>(s)]),
                                                0, nullptr, deferred, direct);
        check(out == Session3TierManager::ParkOutcome::ParkedRam, "CapDirect32: park lands in RAM");
    }
    check(deferred.size() == 1 && mgr2.inflight_ram_count() == 1 &&
          mgr2.inflight_ram_bytes() == payload_sz && mgr2.ram_used_bytes() == 2 * payload_sz,
          "CapDirect32: undrained park_defer_evicts caps inflight queue to 1 job instead of 31");
    for (auto& d : deferred) {
        check(mgr2.prepare_ssd_write(*d.second), "CapDirect32: prepare deferred");
        std::string out_path; bool floor_rej = false; std::vector<std::filesystem::path> fs_ev;
        check(mgr2.execute_ssd_write(*d.second, out_path, floor_rej, fs_ev), "CapDirect32: execute deferred");
        check(mgr2.commit_ssd_write(*d.second, true, out_path, floor_rej, fs_ev, false, true, d.first),
              "CapDirect32: commit deferred");
    }
    check(mgr2.inflight_ram_count() == 0 && mgr2.ram_used_bytes() == payload_sz && mgr2.ssd_entry_count() == 31,
          "CapDirect32: draining 1 deferred job yields all 31 SSD records with accurate ram_used_bytes");
}

void test_donor_pins_serialization_clear_accounting_and_multivictim_cap() {
    using namespace strata::hy4_flash;
    const uint64_t mkey = session_hash_string("hy41-pins-serial");
    const uint64_t gkey = session_hash_string("geom-pins-serial");
    const uint32_t kvfmt = 2;

    // 1. ssd_max_files=1: pinned restore + open RawIo handle survives concurrent worker write & write_sync_direct,
    //    and commit_ssd_write refuses to insert a ghost entry when a file vanishes before commit.
    {
        DirGuard dg{make_temp_dir("pin_max1")};
        Session3TierConfig cfg{};
        cfg.ram_budget_bytes = 256u << 10;
        cfg.ram_max_slots = 1;
        cfg.ssd_dir = dg.path.string();
        cfg.ssd_max_bytes = 64ull << 20;
        cfg.ssd_max_files = 1;
        cfg.ssd_min_free_bytes = 0;

        std::mutex tier_mu;
        Session3TierManager mgr(cfg);
        AsyncSessionSpillWriter writer(tier_mu, mgr);
        writer.start(cfg.ram_budget_bytes, /*debounce_ms=*/0);

        SessionPayload pA = make_session(1, mkey, gkey, kvfmt, 32, 8192, 0);
        SessionPayload pB = make_session(2, mkey, gkey, kvfmt, 32, 8192, 0);
        check(writer.write_sync_direct(std::make_shared<SessionPayload>(pA)),
              "PinMax1: write_sync_direct saves A via worker");

        std::vector<int32_t> qA = pA.ids;
        qA.push_back(999);
        Session3TierManager::Match mA;
        session_disk_detail::RawIo open_io;
        uint64_t open_fsz = 0;
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            mA = mgr.find_best(mkey, gkey, kvfmt, qA, {}, 4, 0);
            check(mA.tier == Session3TierManager::Tier::Ssd && mA.ssd_file_bytes > 0,
                  "PinMax1: find_best selects A with nonzero ssd_file_bytes");
            check(open_io.open_read_regular(mA.ssd_path, open_fsz), "PinMax1: open handle to A under lock");
            mgr.pin_ssd_restore(mA.ssd_path);
        }

        // Write B while A is pinned under ssd_max_files=1 -> A must NOT be pruned while pinned!
        check(writer.write_sync_direct(std::make_shared<SessionPayload>(pB)),
              "PinMax1: concurrent write_sync_direct of B succeeds while A is pinned");
        check(std::filesystem::exists(mA.ssd_path),
              "PinMax1: pinned file A was not deleted by prepare/prune under ssd_max_files=1");

        SessionDiskRecord recA;
        check(SessionDiskStore::load_verified_open(open_io, open_fsz, mkey, gkey, kvfmt, recA) &&
                  recA.rows == pA.rows,
              "PinMax1: load_verified_open recovers A byte-for-byte");
        open_io.close();
        bool need_reconcile = false;
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            mgr.unpin_ssd_restore(mA.ssd_path);
            need_reconcile = mgr.ssd_over_quota();
        }
        check(need_reconcile, "PinMax1: ssd_over_quota detects temporary 2-file overcommit after unpin");
        writer.request_quota_reconcile();
        writer.flush();
        std::size_t disk_files = 0;
        uint64_t disk_bytes = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dg.path)) {
            if (entry.is_regular_file() && entry.path().extension() == ".stpark") {
                ++disk_files;
                disk_bytes += entry.file_size();
            }
        }
        const auto pathB = mgr.ssd_store().path_for_record(pB);
        check(disk_files == 1 && !std::filesystem::exists(mA.ssd_path) && std::filesystem::exists(pathB),
              "PinMax1: quota reconciliation after unpin evicts A and leaves only B on disk");
        check(mgr.ssd_entry_count() == 1 && mgr.stats().ssd_bytes_used == disk_bytes && !mgr.ssd_over_quota(),
              "PinMax1: index entry count and byte total match reconciled disk quota");

        // Ghost-entry guard: commit_ssd_write with a vanished file path must reject instead of inserting a ghost.
        SessionPayload pGhost = make_session(3, mkey, gkey, kvfmt, 32, 8192, 0);
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            const std::size_t before_cnt = mgr.ssd_entry_count();
            const bool committed = mgr.commit_ssd_write(
                pGhost, true, (dg.path / "vanished_nonexistent.stpark").string(), false, {}, true, false, 0);
            check(!committed && mgr.ssd_entry_count() == before_cnt,
                  "PinMax1: commit_ssd_write refuses vanished file and inserts no ghost index entry");
        }
        writer.stop();
    }

    // 2. In-flight RAM donor acquired under tier_mu_ survives concurrent background commit + clear() preserves
    //    untracked byte accounting while an urgent job is stalled behind the slow-SSD barrier.
    {
        DirGuard dg{make_temp_dir("donor_clear")};
        Session3TierConfig cfg{};
        cfg.ram_budget_bytes = 256u << 10;
        cfg.ram_max_slots = 1;
        cfg.ssd_dir = dg.path.string();
        cfg.ssd_max_bytes = 64ull << 20;
        cfg.ssd_max_files = 8;
        cfg.ssd_min_free_bytes = 0;

        std::mutex tier_mu;
        Session3TierManager mgr(cfg);
        AsyncSessionSpillWriter writer(tier_mu, mgr);

        std::mutex bmu;
        std::condition_variable bcv;
        bool hold = true;
        bool entered = false;
        writer.set_before_execute_hook([&](const SessionPayload&, uint64_t) {
            std::unique_lock<std::mutex> lk(bmu);
            entered = true;
            bcv.notify_all();
            bcv.wait(lk, [&] { return !hold; });
        });
        writer.start(cfg.ram_budget_bytes, /*debounce_ms=*/0);

        SessionPayload p0 = make_session(10, mkey, gkey, kvfmt, 32, 16384, 0);
        SessionPayload p1 = make_session(11, mkey, gkey, kvfmt, 32, 16384, 0);
        const std::size_t psz = p0.memory_bytes();

        Session3TierManager::DeferredSpillList evs;
        std::pair<uint64_t, std::shared_ptr<const SessionPayload>> dir;
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            check(mgr.park_defer_evicts(SessionPayload(p0), 0, nullptr, evs, dir) == Session3TierManager::ParkOutcome::ParkedRam,
                  "DonorClear: park p0");
            check(mgr.park_defer_evicts(SessionPayload(p1), 0, nullptr, evs, dir) == Session3TierManager::ParkOutcome::ParkedRam,
                  "DonorClear: park p1 evicts p0 to inflight_ram");
        }
        writer.enqueue_urgent(evs, &dir);
        {
            std::unique_lock<std::mutex> lk(bmu);
            bcv.wait(lk, [&] { return entered; });
        }

        // Acquire p0's shared_ptr under tier_mu_ while it is in inflight_ram_, then clear() while p0 is active!
        std::vector<int32_t> q0 = p0.ids;
        q0.push_back(999);
        std::shared_ptr<const SessionPayload> donor0;
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            const auto m0 = mgr.find_best(mkey, gkey, kvfmt, q0, {}, 4, 0);
            check(m0.tier == Session3TierManager::Tier::Ram, "DonorClear: find_best rescues in-flight p0");
            donor0 = mgr.restore_ram_shared(m0.ram_id);
        }
        check(donor0 && donor0->rows == p0.rows, "DonorClear: acquired shared donor0 under lock");

        // Simulate ConversationCache::clear() while p0 is still actively writing behind barrier.
        writer.cancel_debounced();
        writer.detach_inflight_ids();
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            mgr.clear_ram();
            check(mgr.ram_used_bytes() == 0, "DonorClear: tier_.clear_ram resets tier bytes");
        }
        check(writer.untracked_write_bytes() == psz,
              "DonorClear: untracked_write_bytes retains active urgent job charge after clear()");

        {
            std::lock_guard<std::mutex> lk(bmu);
            hold = false;
        }
        bcv.notify_all();
        writer.flush();
        writer.stop();
        check(writer.untracked_write_bytes() == 0 && donor0->rows == p0.rows,
              "DonorClear: untracked_write_bytes drops to 0 after write finishes while donor0 stays intact");
    }

    // 3. Barrier-driven kMaxUrgentJobs=8 test: hold the worker on job 0, queue exactly 8 urgent jobs,
    //    verify a 9th write_sync_direct submission blocks until a slot opens, and drain cleanly.
    {
        DirGuard dg{make_temp_dir("multivictim")};
        const std::size_t small_rows = 4096;
        SessionPayload sample_small = make_session(100, mkey, gkey, kvfmt, 16, small_rows, 0);
        const std::size_t small_sz = sample_small.memory_bytes();

        Session3TierConfig cfg{};
        cfg.ram_budget_bytes = small_sz * 20;  // generous byte headroom so kMaxUrgentJobs=8 is the active bound
        cfg.ram_max_slots = 12;
        cfg.ssd_dir = dg.path.string();
        cfg.ssd_max_bytes = 64ull << 20;
        cfg.ssd_max_files = 32;
        cfg.ssd_min_free_bytes = 0;

        std::mutex tier_mu;
        Session3TierManager mgr(cfg);
        AsyncSessionSpillWriter writer(tier_mu, mgr);

        std::mutex bmu;
        std::condition_variable bcv;
        bool hold = true;
        bool active_entered = false;
        writer.set_before_execute_hook([&](const SessionPayload&, uint64_t) {
            std::unique_lock<std::mutex> lk(bmu);
            active_entered = true;
            bcv.notify_all();
            bcv.wait(lk, [&] { return !hold; });
        });
        writer.start(cfg.ram_budget_bytes, /*debounce_ms=*/0);

        // Pin the worker inside job 0 behind the barrier.
        Session3TierManager::DeferredSpillList seed_evs;
        seed_evs.emplace_back(0, std::make_shared<SessionPayload>(make_session(99, mkey, gkey, kvfmt, 16, small_rows, 0)));
        writer.enqueue_urgent(seed_evs, nullptr);
        {
            std::unique_lock<std::mutex> lk(bmu);
            bcv.wait(lk, [&] { return active_entered; });
        }

        // Fill all 8 urgent queue slots while the worker is blocked on job 0.
        Session3TierManager::DeferredSpillList batch_evs;
        for (int i = 0; i < 8; ++i) {
            batch_evs.emplace_back(0, std::make_shared<SessionPayload>(make_session(100 + i, mkey, gkey, kvfmt, 16, small_rows, 0)));
        }
        writer.enqueue_urgent(batch_evs, nullptr);
        check(writer.urgent_queue_size() == AsyncSessionSpillWriter::kMaxUrgentJobs &&
                  writer.available_urgent_slots() == 0,
              "MultiVictim: urgent queue deterministically reaches kMaxUrgentJobs (8) behind barrier");

        // A 9th explicit write_sync_direct submission MUST block until the barrier releases a slot!
        std::atomic<bool> ninth_done{false};
        bool ninth_ok = false;
        std::thread ninth_producer([&] {
            ninth_ok = writer.write_sync_direct(
                std::make_shared<SessionPayload>(make_session(200, mkey, gkey, kvfmt, 16, small_rows, 0)));
            ninth_done.store(true, std::memory_order_release);
        });
        writer.wait_until_producer_blocked();
        check(!ninth_done.load(std::memory_order_acquire) &&
                  writer.urgent_queue_size() == AsyncSessionSpillWriter::kMaxUrgentJobs,
              "MultiVictim: 9th write_sync_direct blocks at kMaxUrgentJobs (8) instead of creating a 9th job");

        {
            std::lock_guard<std::mutex> lk(bmu);
            hold = false;
        }
        bcv.notify_all();
        ninth_producer.join();
        writer.flush();
        writer.stop();
        check(ninth_ok && mgr.ssd_entry_count() == 10 && writer.urgent_queue_size() == 0,
              "MultiVictim: all 10 serialized SSD writes complete cleanly after barrier release");
    }

    // 4. Partial enqueue std::bad_alloc wakes the worker for already-queued jobs so flush()/stop() never deadlock.
    {
        DirGuard dg{make_temp_dir("partial_badalloc")};
        Session3TierConfig cfg{};
        cfg.ram_budget_bytes = 512u << 10;
        cfg.ram_max_slots = 1;
        cfg.ssd_dir = dg.path.string();
        cfg.ssd_max_bytes = 64ull << 20;
        cfg.ssd_max_files = 8;
        cfg.ssd_min_free_bytes = 0;

        std::mutex tier_mu;
        Session3TierManager mgr_inj(cfg);
        AsyncSessionSpillWriter writer_inj(tier_mu, mgr_inj);
        writer_inj.start(cfg.ram_budget_bytes, /*debounce_ms=*/0);
        Session3TierManager::DeferredSpillList inj_evs;
        std::pair<uint64_t, std::shared_ptr<const SessionPayload>> inj_dir;
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            mgr_inj.park_defer_evicts(make_session(310, mkey, gkey, kvfmt, 16, 4096, 0), 0, nullptr, inj_evs, inj_dir);
            mgr_inj.park_defer_evicts(make_session(311, mkey, gkey, kvfmt, 16, 4096, 0), 0, nullptr, inj_evs, inj_dir);
            mgr_inj.park_defer_evicts(make_session(312, mkey, gkey, kvfmt, 16, 4096, 0), 0, nullptr, inj_evs, inj_dir);
            mgr_inj.park_defer_evicts(make_session(313, mkey, gkey, kvfmt, 16, 4096, 0), 0, nullptr, inj_evs, inj_dir);
        }
        check(inj_evs.size() == 3, "PartialBadAlloc: 3 evicted victims prepared");
        writer_inj.set_enqueue_hook_for_test([](std::size_t qsz) {
            if (qsz >= 1) throw std::bad_alloc();
        });
        bool threw = false;
        try {
            writer_inj.enqueue_urgent(inj_evs, nullptr);
        } catch (const std::bad_alloc&) {
            threw = true;
            std::lock_guard<std::mutex> lk(tier_mu);
            for (const auto& ev : inj_evs) {
                if (ev.first != 0) mgr_inj.complete_inflight_evict(ev.first);
            }
            inj_evs.clear();
        }
        writer_inj.set_enqueue_hook_for_test(nullptr);
        check(threw, "PartialBadAlloc: injected std::bad_alloc after 1st insertion");
        // Must wake worker & drain the 1st accepted job without hanging!
        writer_inj.flush();
        writer_inj.stop();
        check(mgr_inj.inflight_ram_count() == 0 && mgr_inj.inflight_ram_bytes() == 0 &&
                  mgr_inj.ssd_entry_count() == 1 && mgr_inj.ram_used_bytes() == mgr_inj.ram_resident_bytes(),
              "PartialBadAlloc: accepted job drained cleanly and unqueued IDs released without hang");
    }

    // 5. SSD-only (ram_budget == 0) detached-donor bound + live-pin free-floor reclamation under tier_mu_.
    {
        DirGuard dg{make_temp_dir("ssd_only_donor_and_floor_pin")};
        Session3TierConfig cfg{};
        cfg.ram_budget_bytes = 0;
        cfg.ram_max_slots = 0;
        cfg.ssd_dir = dg.path.string();
        cfg.ssd_max_bytes = 64ull << 20;
        cfg.ssd_max_files = 8;
        cfg.ssd_min_free_bytes = 0;

        std::mutex tier_mu;
        Session3TierManager mgr(cfg);
        AsyncSessionSpillWriter writer(tier_mu, mgr);

        std::mutex bmu;
        std::condition_variable bcv;
        bool hold = true;
        bool active_entered = false;
        writer.set_before_execute_hook([&](const SessionPayload&, uint64_t) {
            std::unique_lock<std::mutex> lk(bmu);
            active_entered = true;
            bcv.notify_all();
            bcv.wait(lk, [&] { return !hold; });
        });
        writer.start(cfg.ram_budget_bytes, /*debounce_ms=*/0);

        SessionPayload pA = make_session(401, mkey, gkey, kvfmt, 32, 8192, 0);
        SessionPayload pB = make_session(402, mkey, gkey, kvfmt, 32, 8192, 0);
        Session3TierManager::DeferredSpillList evs;
        std::pair<uint64_t, std::shared_ptr<const SessionPayload>> dir;
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            const auto out = mgr.park_shared_defer_evicts(
                std::make_shared<SessionPayload>(pA), 0, nullptr, evs, dir, /*allow_sync_fallback=*/false);
            check(out == Session3TierManager::ParkOutcome::SpilledDirectSsd && dir.second != nullptr,
                  "SsdOnlyDonor: direct spill A queued in inflight_ram under budget=0");
        }
        writer.enqueue_urgent(evs, &dir);
        {
            std::unique_lock<std::mutex> lk(bmu);
            bcv.wait(lk, [&] { return active_entered; });
        }

        // Rescue in-flight A under tier_mu_, then let A finish writing so it detaches from inflight_ram_.
        std::vector<int32_t> qA = pA.ids;
        qA.push_back(999);
        Session3TierManager::Match mA;
        std::shared_ptr<const SessionPayload> donorA;
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            mA = mgr.find_best(mkey, gkey, kvfmt, qA, {}, 4, 0);
            check(mA.tier == Session3TierManager::Tier::Ram, "SsdOnlyDonor: rescued in-flight direct spill A");
            donorA = mgr.restore_ram_shared(mA.ram_id, /*count_restore=*/false);
        }
        {
            std::lock_guard<std::mutex> lk(bmu);
            hold = false;
        }
        bcv.notify_all();
        writer.wait_for_write_budget(pB.memory_bytes(), donorA->memory_bytes());
        writer.flush();

        // With budget == 0 and detached donorA live, the transient bound (res + min(donor, est) > budget)
        // MUST trigger so outgoing B is skipped rather than coexisting with donorA.
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            check(!mgr.contains_resident_ram_id(mA.ram_id),
                  "SsdOnlyDonor: rescued direct spill A is not counted as resident RAM");
            const std::size_t bound_lhs =
                mgr.ram_resident_bytes() + std::min(donorA->memory_bytes(), pB.memory_bytes());
            check(bound_lhs > mgr.ram_budget_bytes(),
                  "SsdOnlyDonor: detached-donor bound rejects coexisting B under ram_budget == 0");
        }

        // Verify prepare_ssd_write honors live restore pins during free-floor reclamation under tier_mu_.
        const auto pathA = mgr.ssd_store().path_for_record(pA);
        check(std::filesystem::exists(pathA), "FloorPin: A persisted on disk");
        uint64_t fake_free = 1000;
        // Configure a tight floor that would require reclaiming A unless A is pinned.
        Session3TierConfig cfg_floor = cfg;
        cfg_floor.ssd_min_free_bytes = 1ull << 20;
        Session3TierManager mgr_floor(cfg_floor);
        mgr_floor.ssd_store_mut().set_free_space_probe([&](const std::filesystem::path&, uint64_t& out) {
            out = fake_free;
            return true;
        });
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            // Discover A into index, pin A, then prepare B under low free space: A MUST NOT be unlinked!
            (void) mgr_floor.find_best(mkey, gkey, kvfmt, qA, {}, 4, 0);
            mgr_floor.pin_ssd_restore(pathA);
            std::vector<std::filesystem::path> prot;
            const bool prep_ok = mgr_floor.prepare_ssd_write(pB, &prot);
            check(!prep_ok && std::filesystem::exists(pathA) && mgr_floor.stats().ssd_floor_rejects == 1,
                  "FloorPin: prepare_ssd_write rejects under floor without unlinking live-pinned A");
            mgr_floor.unpin_ssd_restore(pathA);
        }
        writer.stop();
    }
}

}  // namespace

int main() {
    test_32_session_cascade_and_cross_restart();
    test_subagent_protection_and_oversized_direct_spill();
    test_vision_image_spans_and_distinct_same_token_images();
    test_v1_backcompat_corruption_and_stale_tmp_cleanup();
    test_disk_floor_and_lru_eviction();
    test_hip_stage1_adapter();
    test_sycl_stage1_adapter();
    test_metal_stage1_adapter();
    test_f2_rope_delta_session_persistence();
    test_c2_same_chat_prefix_supersede();
    test_zero_copy_shared_and_deferred_evict_rescue();
    test_slow_ssd_barrier_throttles_urgent_queue_and_accounts_memory();
    test_donor_pins_serialization_clear_accounting_and_multivictim_cap();
    std::printf("session_3tier_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
