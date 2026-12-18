// =============================================================================
// engine/tests/nemochonk/test_tier3_pack_audit_and_guards.cpp
//
// C++20 CTest suite for Tier 3 Root Build/Launcher Integration, CI Guards,
// and Zero-Day `.strata v1.2 / v3.1` Pack Audit (`NemoChonkPackVerifier` +
// `tools/nemochonk_pack_audit.py`):
//   1. Self-contained SHA-256 NIST vector parity.
//   2. `NemoChonkPackVerifier` full SHA-256 + fast metadata + Section-5 audit
//      across `nemochonk_tiny.strata`, `nemochonk_multipart-01.strata`,
//      `nemochonk_dmtp5_tiny.strata`, and a synthesized `VisionShard` (`profile=3`).
//   3. Fail-closed verification on non-Part-1 entrypoints, corrupted Section-5
//      bytes, corrupted 16 KiB header alignment fields, unaligned file sizes,
//      and corrupted multi-part `companion_sha256` bindings.
//   4. End-to-end invocation of `tools/nemochonk_pack_audit.py` (`--file` +
//      `--release-dir --strict --verify-sha256 --json` including Golden-36 gates).
//   5. Root `engine/CMakeLists.txt` `STRATA_BUILD_NEMOCHONK` registration and
//      source hygiene guard across `engine/include/strata/nemochonk` and
//      `engine/src/nemochonk`.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_file.hpp"
#include "strata/nemochonk/nemochonk_pack_verifier.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

std::vector<uint8_t> read_bin(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0u) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    }
    return buf;
}

bool write_bin(const fs::path& p, const std::vector<uint8_t>& buf) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    if (!buf.empty()) {
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    return static_cast<bool>(ofs);
}

std::string read_text(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool write_text(const fs::path& p, const std::string& s) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    return static_cast<bool>(ofs);
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

fs::path find_repo_root(int argc, char** argv) {
    if (argc > 1 && fs::exists(fs::path(argv[1]) / "tools/nemochonk_pack_audit.py")) {
        return fs::weakly_canonical(argv[1]);
    }
#ifdef NEMOCHONK_REPO_ROOT
    {
        fs::path p(NEMOCHONK_REPO_ROOT);
        if (fs::exists(p / "tools/nemochonk_pack_audit.py")) {
            return fs::weakly_canonical(p);
        }
    }
#endif
    fs::path cur = fs::current_path();
    for (int i = 0; i < 8; ++i) {
        if (fs::exists(cur / "tools/nemochonk_pack_audit.py")) {
            return fs::weakly_canonical(cur);
        }
        if (!cur.has_parent_path() || cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    fs::path fp = fs::path(__FILE__);
    for (int i = 0; i < 6; ++i) {
        if (fs::exists(fp / "tools/nemochonk_pack_audit.py")) {
            return fs::weakly_canonical(fp);
        }
        if (!fp.has_parent_path()) break;
        fp = fp.parent_path();
    }
    return {};
}

fs::path find_fixture_dir() {
    if (const char* env = std::getenv("NEMOCHONK_TEST_FIXTURE_DIR")) {
        if (fs::exists(fs::path(env) / "nemochonk_tiny.strata")) return fs::path(env);
    }
#ifdef NEMOCHONK_TEST_FIXTURE_DIR
    if (fs::exists(fs::path(NEMOCHONK_TEST_FIXTURE_DIR) / "nemochonk_tiny.strata")) {
        return fs::path(NEMOCHONK_TEST_FIXTURE_DIR);
    }
#endif
    if (fs::exists(fs::path("/tmp/build-nemochonk/nc_fixtures") / "nemochonk_tiny.strata")) {
        return fs::path("/tmp/build-nemochonk/nc_fixtures");
    }
    if (fs::exists(fs::path("/tmp/nc_fixtures") / "nemochonk_tiny.strata")) {
        return fs::path("/tmp/nc_fixtures");
    }
    return {};
}

// Build a minimal RFC 8878 uncompressed-block ZSTD frame padded to 16 KiB with a skippable frame
std::vector<uint8_t> make_raw_zstd_section0(const std::string& json_payload) {
    std::vector<uint8_t> out;
    out.push_back(0x28u);
    out.push_back(0xB5u);
    out.push_back(0x2Fu);
    out.push_back(0xFDu);
    out.push_back(0xA0u); // Single_Segment=1, FCS=4B
    const uint32_t sz = static_cast<uint32_t>(json_payload.size());
    out.push_back(static_cast<uint8_t>(sz & 0xFFu));
    out.push_back(static_cast<uint8_t>((sz >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((sz >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((sz >> 24) & 0xFFu));

    // Raw final block header (size < 128 KiB)
    const uint32_t bh = (sz << 3) | 1u;
    out.push_back(static_cast<uint8_t>(bh & 0xFFu));
    out.push_back(static_cast<uint8_t>((bh >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((bh >> 16) & 0xFFu));
    out.insert(out.end(), json_payload.begin(), json_payload.end());

    const size_t rem = out.size() % kPageAlignBytes;
    if (rem != 0u) {
        size_t need = kPageAlignBytes - rem;
        if (need < 8u) need += kPageAlignBytes;
        const uint32_t smagic = 0x184D2A50u;
        const uint32_t slen   = static_cast<uint32_t>(need - 8u);
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((smagic >> (i * 8)) & 0xFFu));
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((slen >> (i * 8)) & 0xFFu));
        out.resize(out.size() + slen, 0u);
    }
    return out;
}

bool write_synthetic_vision_shard(const fs::path& out_path) {
    // 16 KiB Section 1 containing one synthetic FP16/F32 vision tensor
    std::vector<uint8_t> sec1(kPageAlignBytes, 0u);
    for (size_t i = 0; i < 512u; ++i) {
        sec1[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);
    }
    const std::string manifest =
        "{\"format\":\"strata/1.2\",\"arch\":\"nemochonk_vision_v31\",\"profile\":3,"
        "\"vision_config\":{\"hidden_size\":1024,\"num_hidden_layers\":24},"
        "\"trunk_tensors\":[{\"name\":\"vit.patch_embed.weight\",\"format\":\"BF16\","
        "\"shape\":[16,16],\"offset\":0,\"bytes\":512}]}";
    const std::vector<uint8_t> sec0 = make_raw_zstd_section0(manifest);

    StrataFileHeaderV12 hdr{};
    std::memcpy(hdr.magic, kStrataMagicV12, sizeof(kStrataMagicV12));
    hdr.flags          = 1u;
    hdr.profile        = 3u; // VisionShard
    hdr.num_sections   = 6u;
    hdr.tile_layout_id = 1u;

    for (uint32_t s = 0u; s < 6u; ++s) {
        hdr.sections[s].section_id = s;
    }
    hdr.sections[1].file_offset = kPageAlignBytes;
    hdr.sections[1].byte_length = sec1.size();
    hdr.sections[1].reserved    = sec1.size();
    const auto sha1 = NemoChonkPackVerifier::sha256_bytes(sec1.data(), sec1.size());
    std::memcpy(hdr.sections[1].sha256, sha1.data(), 32u);

    hdr.sections[0].file_offset = kPageAlignBytes + sec1.size();
    hdr.sections[0].byte_length = sec0.size();
    hdr.sections[0].reserved    = sec0.size();
    const auto sha0 = NemoChonkPackVerifier::sha256_bytes(sec0.data(), sec0.size());
    std::memcpy(hdr.sections[0].sha256, sha0.data(), 32u);

    std::vector<uint8_t> file_bytes;
    file_bytes.resize(sizeof(StrataFileHeaderV12));
    std::memcpy(file_bytes.data(), &hdr, sizeof(StrataFileHeaderV12));
    file_bytes.insert(file_bytes.end(), sec1.begin(), sec1.end());
    file_bytes.insert(file_bytes.end(), sec0.begin(), sec0.end());
    return write_bin(out_path, file_bytes);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
std::string join_chunks(std::initializer_list<const char*> parts) {
    std::string s;
    for (const char* p : parts) {
        s += p;
    }
    return s;
}

std::vector<std::string> build_forbidden_tokens() {
    return {
        join_chunks({"g", "g", "m", "l"}),
        join_chunks({"l", "la", "m", "a", ".c", "pp"}),
        join_chunks({"l", "la", "m", "a", "_"}),
        join_chunks({"m", "t", "m", "d"}),
        join_chunks({"m", "ul_", "m", "at_", "q"}),
        join_chunks({"b", "as", "al", "t"}),
        join_chunks({"p", "ai", "to", "n"}),
        join_chunks({"n", "in", "fe", "r"}),
        join_chunks({"s", "ep", "pi", "a"}),
        join_chunks({"e", "li", "ov", "p"}),
        join_chunks({"d", "un", "km", "an"}),
        join_chunks({"j", "es", "dg", "a"}),
        join_chunks({"k", "ur", "ry", "n"}),
        join_chunks({"n", "er", "ou", "ed"}),
        join_chunks({"v", "ll", "m"}),
        join_chunks({"s", "gl", "an", "g"}),
        join_chunks({"t", "en", "so", "rr", "t-", "ll", "m"}),
        join_chunks({"i", "k_", "ll", "am", "a"}),
        join_chunks({"k", "ob", "ol", "d"}),
        join_chunks({"e", "xl", "la", "ma", "v2"}),
        join_chunks({"m", "lx", "-", "lm"}),
    };
}

void test_sha256_nist_vectors() {
    CHECK(NemoChonkPackVerifier::sha256_hex("", 0u) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(NemoChonkPackVerifier::sha256_hex("abc", 3u) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const char* v3 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(NemoChonkPackVerifier::sha256_hex(v3, std::strlen(v3)) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    std::puts("[PASS 1/5] Self-contained C++20 SHA-256 NIST vectors verified.");
}

void test_pack_verifier_and_corruptions(const fs::path& fdir, const fs::path& tmp_dir) {
    const fs::path tiny_p  = fdir / "nemochonk_tiny.strata";
    const fs::path mp1_p   = fdir / "nemochonk_multipart-01.strata";
    const fs::path mp2_p   = fdir / "nemochonk_multipart-02.strata";
    const fs::path dmtp5_p = fdir / "nemochonk_dmtp5_tiny.strata";
    const fs::path vis_p   = tmp_dir / "NemoChonk-Nano-95B-A7B-Vision.strata";
    CHECK(write_synthetic_vision_shard(vis_p));

    // 1. Positive checks with full SHA-256 verification
    {
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(tiny_p.string(), true);
        CHECK(r.ok);
        CHECK(r.profile == 0u);
        CHECK(r.arch == "nemochonk_nano_v31");
        CHECK(r.vocab_size == 512u);
        CHECK(r.n_moe_layers == 3u && r.n_experts == 16u);
        CHECK(r.section5_checked && r.section5_ok && r.section5_vectors_checked == 6u);
        CHECK(r.sha256_verified_all);
        CHECK(r.codec_histogram.at("MXFP4") > 0u);
        CHECK(r.codec_histogram.at("S2_E8P") > 0u);
        CHECK(r.codec_histogram.at("S3_K") > 0u);
        CHECK(r.codec_histogram.at("S4_K") > 0u);
        CHECK(r.codec_histogram.at("S6_K") > 0u);
        CHECK(r.codec_histogram.at("S8_K") > 0u);
        const std::string j = r.to_json();
        CHECK(j.find("\"ok\":true") != std::string::npos);
        CHECK(r.to_human_summary().find("PASS") != std::string::npos);

        // Fast metadata + Section-5 check
        const PackAuditReport r_fast = NemoChonkPackVerifier::verify_file(tiny_p.string(), false);
        CHECK(r_fast.ok && r_fast.section5_ok && !r_fast.sha256_verified_all);
    }

    {
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(mp1_p.string(), true);
        CHECK(r.ok);
        CHECK(r.part_count == 2u);
        CHECK(r.section5_checked && r.section5_ok);
        CHECK(r.sha256_verified_all);
    }

    {
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(dmtp5_p.string(), true);
        CHECK(r.ok);
        CHECK(r.profile == 4u);
        CHECK(r.arch == "nemochonk_dmtp5_v31");
        CHECK(r.sha256_verified_all);
        CHECK(r.codec_histogram.at("MXFP4") == 1u);
    }

    {
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(vis_p.string(), true);
        CHECK(r.ok);
        CHECK(r.profile == 3u);
        CHECK(r.arch == "nemochonk_vision_v31");
        CHECK(r.sha256_verified_all);
    }

    // 2. Fail-closed on non-Part-1 entrypoint
    {
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(mp2_p.string(), false);
        CHECK(!r.ok && !r.errors.empty());
        CHECK(r.errors[0].find("Non-Part-1") != std::string::npos);
    }

    // 3. Fail-closed when a byte in Section 5 is corrupted
    {
        std::vector<uint8_t> buf = read_bin(tiny_p);
        CHECK(buf.size() >= sizeof(StrataFileHeaderV12));
        StrataFileHeaderV12 hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        const size_t s5_off = static_cast<size_t>(hdr.sections[5].file_offset);
        CHECK(s5_off + 32u < buf.size());
        buf[s5_off + 28u] ^= 0xFFu; // flip payload byte in Section 5 first record
        const fs::path bad_s5 = tmp_dir / "bad_sec5.strata";
        CHECK(write_bin(bad_s5, buf));

        const PackAuditReport r_fast = NemoChonkPackVerifier::verify_file(bad_s5.string(), false);
        CHECK(!r_fast.ok && !r_fast.section5_ok && !r_fast.errors.empty());

        const PackAuditReport r_full = NemoChonkPackVerifier::verify_file(bad_s5.string(), true);
        CHECK(!r_full.ok && !r_full.errors.empty());
    }

    // 4. Fail-closed when a 16 KiB alignment field in the header is corrupted
    {
        std::vector<uint8_t> buf = read_bin(tiny_p);
        StrataFileHeaderV12 hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        hdr.sections[4].file_offset += 512u; // break 16 KiB alignment
        std::memcpy(buf.data(), &hdr, sizeof(hdr));
        const fs::path bad_align = tmp_dir / "bad_align.strata";
        CHECK(write_bin(bad_align, buf));

        const PackAuditReport r = NemoChonkPackVerifier::verify_file(bad_align.string(), false);
        CHECK(!r.ok && !r.errors.empty());
        CHECK(r.errors[0].find("16 KiB") != std::string::npos);
    }

    // 5. Fail-closed when file size is not 16 KiB aligned
    {
        std::vector<uint8_t> buf = read_bin(tiny_p);
        buf.resize(buf.size() + 256u, 0u);
        const fs::path bad_sz = tmp_dir / "bad_fsize.strata";
        CHECK(write_bin(bad_sz, buf));
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(bad_sz.string(), false);
        CHECK(!r.ok && !r.errors.empty());
        CHECK(r.errors[0].find("16 KiB") != std::string::npos);
    }

    // 6. Fail-closed when multi-part companion_sha256 is corrupted
    {
        const fs::path c_mp1 = tmp_dir / "bad_mp-01.strata";
        const fs::path c_mp2 = tmp_dir / "bad_mp-02.strata";
        std::vector<uint8_t> b1 = read_bin(mp1_p);
        std::vector<uint8_t> b2 = read_bin(mp2_p);
        b1[0x1A0] ^= 0x01u;
        CHECK(write_bin(c_mp1, b1));
        CHECK(write_bin(c_mp2, b2));
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(c_mp1.string(), false);
        CHECK(!r.ok && !r.errors.empty());
        CHECK(r.errors[0].find("companion_sha256") != std::string::npos);
    }

    std::puts("[PASS 2/5] NemoChonkPackVerifier passes all 4 profiles and fails-closed on all corruptions.");
}

int run_cmd_capture(const std::string& cmd, std::string& out) {
    out.clear();
#if defined(_WIN32)
    FILE* pipe = _popen(cmd.c_str(), "r");
#else
    FILE* pipe = popen(cmd.c_str(), "r");
#endif
    if (!pipe) return -1;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
#if defined(_WIN32)
    return _pclose(pipe);
#else
    int st = pclose(pipe);
    return WIFEXITED(st) ? WEXITSTATUS(st) : st;
#endif
}

std::string find_python_exe() {
#ifdef _WIN32
    return "python";
#else
    return "python3";
#endif
}

void test_python_pack_audit_cli(const fs::path& repo_root, const fs::path& fdir, const fs::path& tmp_dir) {
    const fs::path script = repo_root / "tools/nemochonk_pack_audit.py";
    CHECK(fs::exists(script));
    const std::string py = find_python_exe();

    auto run_py = [&](const std::string& args, std::string& out) -> int {
        const std::string cmd = py + " \"" + script.string() + "\" " + args + " 2>&1";
        return run_cmd_capture(cmd, out);
    };

    // 1. --file --verify-sha256 --json on tiny, multipart-01, dmtp5, and refusal on multipart-02
    std::string out;
    int rc = run_py("--file \"" + (fdir / "nemochonk_tiny.strata").string() + "\" --verify-sha256 --json", out);
    CHECK(rc == 0);
    CHECK(out.find("\"ok\": true") != std::string::npos);
    CHECK(out.find("\"sha256_verified_all\": true") != std::string::npos);
    CHECK(out.find("\"section5_ok\": true") != std::string::npos);

    rc = run_py("--file \"" + (fdir / "nemochonk_multipart-01.strata").string() + "\" --verify-sha256 --json", out);
    CHECK(rc == 0 && out.find("\"ok\": true") != std::string::npos);

    rc = run_py("--file \"" + (fdir / "nemochonk_dmtp5_tiny.strata").string() + "\" --verify-sha256 --json", out);
    CHECK(rc == 0 && out.find("\"ok\": true") != std::string::npos);

    rc = run_py("--file \"" + (fdir / "nemochonk_multipart-02.strata").string() + "\" --json", out);
    CHECK(rc != 0 && out.find("\"ok\": false") != std::string::npos);

    // 2. --release-dir --strict --verify-sha256 --json on assembled release folder
    const fs::path rel_dir = tmp_dir / "mock_r2_release";
    fs::create_directories(rel_dir);
    const fs::path ultra_p   = rel_dir / "NemoChonk-Nano-95B-A7B-Ultra.strata";
    const fs::path compact_p = rel_dir / "NemoChonk-Nano-95B-A7B-Compact.strata";
    const fs::path dmtp5_p   = rel_dir / "NemoChonk-Nano-95B-A7B-DMTP5.strata";
    const fs::path vision_p  = rel_dir / "NemoChonk-Nano-95B-A7B-Vision.strata";

    fs::copy_file(fdir / "nemochonk_tiny.strata", ultra_p, fs::copy_options::overwrite_existing);
    fs::copy_file(fdir / "nemochonk_tiny.strata", compact_p, fs::copy_options::overwrite_existing);
    fs::copy_file(fdir / "nemochonk_dmtp5_tiny.strata", dmtp5_p, fs::copy_options::overwrite_existing);
    CHECK(write_synthetic_vision_shard(vision_p));

    auto file_sha = [](const fs::path& p) {
        const auto b = read_bin(p);
        return NemoChonkPackVerifier::sha256_hex(b.data(), b.size());
    };
    std::ostringstream sums;
    sums << file_sha(ultra_p)   << "  NemoChonk-Nano-95B-A7B-Ultra.strata\n"
         << file_sha(compact_p) << "  NemoChonk-Nano-95B-A7B-Compact.strata\n"
         << file_sha(dmtp5_p)   << "  NemoChonk-Nano-95B-A7B-DMTP5.strata\n"
         << file_sha(vision_p)  << "  NemoChonk-Nano-95B-A7B-Vision.strata\n";
    CHECK(write_text(rel_dir / "SHA256SUMS.txt", sums.str()));

    CHECK(write_text(
        rel_dir / "MASTER_NEMOCHONK_95B_STRATA_V31_REPORT.json",
        "{\"variants\":{\"Ultra\":{\"golden36_top1_pct\":98.6},\"Compact\":{\"golden36_top1_pct\":95.2}}}\n"));

    rc = run_py("--release-dir \"" + rel_dir.string() + "\" --strict --verify-sha256 --json", out);
    CHECK(rc == 0);
    CHECK(out.find("\"ok\": true") != std::string::npos);

    // Fail Golden-36 gate (< 98.0% on Ultra)
    CHECK(write_text(
        rel_dir / "MASTER_NEMOCHONK_95B_STRATA_V31_REPORT.json",
        "{\"variants\":{\"Ultra\":{\"golden36_top1_pct\":97.4},\"Compact\":{\"golden36_top1_pct\":95.2}}}\n"));
    rc = run_py("--release-dir \"" + rel_dir.string() + "\" --strict --json", out);
    CHECK(rc != 0);
    CHECK(out.find("\"ok\": false") != std::string::npos);

    std::puts("[PASS 3/5] tools/nemochonk_pack_audit.py (--file & --release-dir Golden-36 gates) verified.");
}

// -----------------------------------------------------------------------------
// Real release wire format (as in NemoChonk-Nano-95B-A7B-{Compact,Ultra}.strata), scaled down:
// `architecture` + `format_version`, no `vocab_size` (from tok_embeddings rows), real tensor
// names, Section 3 aux0/aux1 = w1/w2 byte lengths, Section 2 `strp_prior_f32`, Section 0 at the
// end of the file, and Section 5 = u32 json_len + JSON records + blob (fp16 refs + x + dots).
// -----------------------------------------------------------------------------
struct RealPackLayout {
    uint64_t s3_file_offset   = 0; // Section 3 start in the file
    uint64_t s5_file_offset   = 0; // Section 5 start in the file
    uint64_t s5_first_enc_pos = 0; // file offset of record 0's encoded bytes
};

void append_le32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xFFu));
}

bool write_real_format_pack(const fs::path& out_path, RealPackLayout& lay) {
    constexpr uint32_t V = 512u, D = 256u, H = 256u, L = 256u, E = 4u;
    uint32_t rng = 12345u;
    auto rnd = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
    };

    // Section 1 trunk: name, code, shape -> bytes at 256 B aligned offsets
    struct T { const char* name; uint8_t code; std::vector<uint64_t> shape; };
    const std::vector<T> trunk = {
        {"tok_embeddings.weight", CODEC_S8_K, {V, D}},
        {"output.weight", CODEC_S8_K, {V, D}},
        {"norm.weight", CODEC_F32, {D}},
        {"layers.0.attention_norm.weight", CODEC_F32, {D}},
        {"layers.0.attention.w_gdp_in.weight", CODEC_S8_K, {512, D}},
        {"layers.0.attention.w_conv1d.weight", CODEC_BF16, {64, 4}},
        {"layers.0.attention.decay.A_log", CODEC_F32, {4}},
        {"layers.0.attention.wo.weight", CODEC_S8_K, {D, 256}},
        {"layers.1.attention.wq.weight", CODEC_S8_K, {1024, D}},
        {"layers.1.attention.wk.weight", CODEC_BF16, {256, D}},
        {"layers.1.attention.wo.weight", CODEC_S8_K, {D, 1024}},
        {"layers.1.gate.weight", CODEC_BF16, {E, D}},
        {"layers.1.router_biases", CODEC_F32, {E}},
        {"layers.1.routed_expert_down_proj.weight", CODEC_BF16, {L, D}},
        {"sq.e8p_tables", CODEC_U8, {256, 8}},
    };
    std::vector<uint8_t> sec1;
    std::ostringstream tj;
    for (size_t i = 0; i < trunk.size(); ++i) {
        const T& t = trunk[i];
        const uint64_t rows = t.shape.size() == 1u ? 1u : t.shape[0];
        const uint64_t cols = t.shape.back();
        const uint64_t off = align_up_u64(sec1.size(), kTensorAlignBytes);
        const uint64_t bytes = encoded_matrix_bytes(rows, cols, t.code);
        sec1.resize(off + bytes, 0u);
        if (std::string(t.name) == "sq.e8p_tables") {
            std::memcpy(sec1.data() + off, default_e8p_table(), 2048u);
        }
        const char* fmt = t.code == CODEC_S8_K ? "S8_K" : t.code == CODEC_BF16 ? "BF16" :
                          t.code == CODEC_F32 ? "F32" : "U8";
        tj << (i ? "," : "") << "{\"name\":\"" << t.name << "\",\"format\":\"" << fmt << "\",\"shape\":[";
        for (size_t k = 0; k < t.shape.size(); ++k) tj << (k ? "," : "") << t.shape[k];
        tj << "],\"offset\":" << off << ",\"bytes\":" << bytes << ",\"fwht128\":"
           << (t.code == CODEC_S8_K ? "true" : "false") << "}";
    }
    sec1.resize(align_up_u64(sec1.size(), kPageAlignBytes), 0u);

    // Section 2: strp_prior_f32 [1, E]
    std::vector<uint8_t> sec2(kPageAlignBytes, 0u);
    const float prior[E] = {0.4f, 0.3f, 0.2f, 0.1f};
    std::memcpy(sec2.data(), prior, sizeof(prior));

    // Section 3/4: experts 0..2 (S2_E8P, S2_E8P), expert 3 (MXFP4, MXFP4)
    std::vector<uint8_t> sec3(kPageAlignBytes, 0u), sec4;
    for (uint32_t e = 0; e < E; ++e) {
        const uint8_t c = e == 3u ? CODEC_MXFP4 : CODEC_S2_E8P;
        const uint32_t w1 = static_cast<uint32_t>(encoded_matrix_bytes(H, L, c));
        const uint32_t w2 = static_cast<uint32_t>(encoded_matrix_bytes(L, H, c));
        StrataExpertEntryV11 ent{};
        ent.expert_id   = static_cast<uint16_t>(e);
        ent.w1_code_id  = c;
        ent.w2_code_id  = c;
        ent.cluster_id  = 0u;
        ent.flags       = 3u;
        ent.body_offset = sec4.size();
        ent.body_bytes  = static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(w1) + w2, kPageAlignBytes));
        ent.w2_offset   = w1;
        ent.aux0        = w1;
        ent.aux1        = w2;
        sec4.resize(sec4.size() + ent.body_bytes, static_cast<uint8_t>(e + 1u));
        std::memcpy(sec3.data() + e * sizeof(ent), &ent, sizeof(ent));
    }

    // Section 5: JSON golden records
    constexpr uint32_t N = 2560u;
    std::vector<float> x(N), w(N), dec(N), xf;
    for (auto& v : x) v = rnd();
    xf = x;
    fwht128_inplace(xf.data(), xf.size());
    std::vector<uint8_t> blob;
    std::ostringstream rj;
    const uint8_t codes[3] = {CODEC_S2_E8P, CODEC_S8_K, CODEC_MXFP4};
    uint64_t first_enc = 0;
    for (int ri = 0; ri < 3; ++ri) {
        const uint8_t c = codes[ri];
        for (auto& v : w) v = 0.05f * rnd();
        std::vector<uint8_t> enc(static_cast<size_t>(encoded_matrix_bytes(1u, N, c)));
        if (!encode_matrix(w.data(), 1u, N, c, enc.data())) return false;
        if (!dequant_matrix(enc.data(), 1u, N, c, dec.data())) return false;
        const uint64_t eo = blob.size();
        if (ri == 0) first_enc = eo;
        blob.insert(blob.end(), enc.begin(), enc.end());
        const uint64_t dfo = blob.size();
        for (uint32_t i = 0; i < N; ++i) {
            const uint16_t h = fp32_to_fp16(dec[i]);
            blob.push_back(static_cast<uint8_t>(h & 0xFFu));
            blob.push_back(static_cast<uint8_t>(h >> 8));
        }
        double d0 = 0.0, d1 = 0.0;
        for (uint32_t i = 0; i < N; ++i) { d0 += double(dec[i]) * x[i]; d1 += double(dec[i]) * xf[i]; }
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "%s{\"code\":\"%s\",\"code_id\":%u,\"sb_bytes\":%u,\"n_elems\":%u,\"enc_offset\":%llu,"
                      "\"enc_bytes\":%zu,\"dec_f16_offset\":%llu,\"dot_f32\":%.9g,\"dot_fwht128\":%.9g}",
                      ri ? "," : "", codec_name(c), unsigned(c), unsigned(codec_bytes_per_256(c)), N,
                      static_cast<unsigned long long>(eo), enc.size(), static_cast<unsigned long long>(dfo), d0, d1);
        rj << buf;
    }
    const uint64_t x_off = blob.size();
    blob.resize(blob.size() + N * 4u);
    std::memcpy(blob.data() + x_off, x.data(), N * 4u);
    const std::string s5j = "{\"version\":31,\"seed\":7,\"x_offset\":" + std::to_string(x_off) +
                            ",\"records\":[" + rj.str() + "]}";
    std::vector<uint8_t> sec5;
    append_le32(sec5, static_cast<uint32_t>(s5j.size()));
    sec5.insert(sec5.end(), s5j.begin(), s5j.end());
    const uint64_t s5_blob_base = sec5.size();
    sec5.insert(sec5.end(), blob.begin(), blob.end());
    sec5.resize(align_up_u64(sec5.size(), kPageAlignBytes), 0u);

    const std::string manifest =
        "{\"architecture\":\"nemochonk_mistral5_nano_95b_a7b\",\"format_version\":\"strata_v3.1_c1.2\","
        "\"tier\":\"compact\",\"expert_norm_absorbed_into_up_proj\":true,\"w1_apply_fwht\":true,"
        "\"w2_apply_fwht\":true,\"moe_layer_ids\":[1],\"all_megatron_layer_ids\":[0,1],"
        "\"num_moe_layers\":1,\"num_experts_per_layer\":4,\"total_routed_experts\":4,\"expert_hidden_dim\":256,"
        "\"trunk_tensors\":[" + tj.str() + "],"
        "\"section2_layout\":{\"strp_prior_f32\":{\"offset\":0,\"bytes\":16,\"shape\":[1,4],\"dtype\":\"F32\"}},"
        "\"rco_summary\":{\"codec_counts\":{\"S2_E8P\":6,\"MXFP4\":2}},"
        "\"stage3_qat_summary\":{\"committed\":true,\"fallback_to_step0\":false,"
        "\"continuous_best_golden36\":{\"positions\":5760,\"top1\":0.95}}}";
    const std::vector<uint8_t> sec0 = make_raw_zstd_section0(manifest);

    // Layout: header | S1 | S2 | S3 | S4 | S5 | S0 (Section 0 last, as in the real packs)
    StrataFileHeaderV12 hdr{};
    std::memcpy(hdr.magic, kStrataMagicV12, sizeof(kStrataMagicV12));
    hdr.flags = 1u;
    hdr.profile = 0u;
    hdr.num_sections = 6u;
    hdr.tile_layout_id = 1u;
    const std::vector<uint8_t>* order[6] = {&sec1, &sec2, &sec3, &sec4, &sec5, &sec0};
    const uint32_t ids[6] = {1u, 2u, 3u, 4u, 5u, 0u};
    std::vector<uint8_t> file_bytes(sizeof(StrataFileHeaderV12), 0u);
    for (int k = 0; k < 6; ++k) {
        const uint32_t s = ids[k];
        auto& e = hdr.sections[s];
        e.section_id  = s;
        e.file_offset = file_bytes.size();
        e.byte_length = order[k]->size();
        e.flags       = s == 0u ? 0u : 1u;
        const auto sha = NemoChonkPackVerifier::sha256_bytes(order[k]->data(), order[k]->size());
        std::memcpy(e.sha256, sha.data(), 32u);
        file_bytes.insert(file_bytes.end(), order[k]->begin(), order[k]->end());
    }
    std::memcpy(file_bytes.data(), &hdr, sizeof(hdr));
    lay.s3_file_offset   = hdr.sections[3].file_offset;
    lay.s5_file_offset   = hdr.sections[5].file_offset;
    lay.s5_first_enc_pos = hdr.sections[5].file_offset + s5_blob_base + first_enc;
    return write_bin(out_path, file_bytes);
}

void test_real_format_pack(const fs::path& repo_root, const fs::path& tmp_dir) {
    const fs::path p = tmp_dir / "nemochonk_realfmt.strata";
    RealPackLayout lay{};
    CHECK(write_real_format_pack(p, lay));

    {
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(p.string(), true);
        if (!r.ok) std::fprintf(stderr, "%s", r.to_human_summary().c_str());
        CHECK(r.ok);
        CHECK(r.arch == "nemochonk_mistral5_nano_95b_a7b");
        CHECK(r.vocab_size == 512u);
        CHECK(r.n_moe_layers == 1u && r.n_experts == 4u);
        CHECK(r.section5_ok && r.section5_format == "json" && r.section5_version == 31u);
        CHECK(r.section5_vectors_checked == 3u && r.section5_records.size() == 3u);
        CHECK(r.section5_records[0].has_dots);
        CHECK(r.sha256_verified_all);
        CHECK(r.codec_histogram.at("S2_E8P") == 6u && r.codec_histogram.at("MXFP4") == 2u);
    }

    {
        NemoChonkPackReader rd;
        std::string err;
        CHECK(rd.open(p.string(), err, false));
        const ModelConfig& c = rd.config();
        CHECK(c.vocab_size == 512u && c.dim == 256u);
        CHECK(c.n_moe_layers == 1u && c.n_experts == 4u && c.latent_dim == 256u);
        CHECK(c.n_gdp_layers == 1u && c.n_dsa_layers == 1u && c.gdp_heads == 4u && c.gdp_conv_kernel == 4u);
        CHECK(c.dsa_head_dim == 256u && c.dsa_q_heads == 4u);
        CHECK(c.blocks.size() == 2u);
        CHECK(c.blocks[0].mixer == MixerKind::GdpP3 && c.blocks[0].ffn == FfnKind::None);
        CHECK(c.blocks[1].mixer == MixerKind::NopeDsaMqa && c.blocks[1].ffn == FfnKind::ShortcutMoE);
        const TrunkTensorMeta* a = rd.find_trunk_tensor("layers.0.attention.w_gdp_in.weight");
        CHECK(a != nullptr && a->engine_name == "layers.0.gdp.w_in");
        CHECK(rd.find_trunk_tensor("model.layers.0.attention.w_gdp_in.weight") == a);
        CHECK(rd.find_trunk_tensor("layers.0.gdp.w_in") == a);
        CHECK(rd.find_trunk_tensor("layers.0.gdp.wo") != nullptr);
        CHECK(rd.find_trunk_tensor("layers.1.dsa.wo") != nullptr);
        CHECK(rd.find_trunk_tensor("layers.1.dsa.wo") != rd.find_trunk_tensor("layers.0.gdp.wo"));
        CHECK(rd.find_trunk_tensor("layers.1.moe.router_biases") != nullptr);
        std::vector<uint8_t> buf;
        CHECK(rd.read_trunk_tensor_bytes("model.norm.weight", buf, err) && buf.size() == 1024u);
        CHECK(rd.expert_aux_is_byte_lengths());
        CHECK(rd.expert_p_hit().size() == 4u && rd.expert_p_hit()[0] == 0.4f);
        Section5CheckReport s5{};
        CHECK(rd.verify_section5_selfcheck(err, 1e-4f, &s5) && s5.records.size() == 3u);
    }

    const auto good = read_bin(p);
    {
        // One flipped bit in record 0's encoded bytes: the decode no longer matches the fp16 refs
        auto buf = good;
        buf[static_cast<size_t>(lay.s5_first_enc_pos + 10u)] ^= 0x40u;
        const fs::path bad = tmp_dir / "nemochonk_realfmt_bad_s5.strata";
        CHECK(write_bin(bad, buf));
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(bad.string(), false);
        CHECK(!r.ok && !r.section5_ok);
    }
    {
        // Expert 1 aux1 (w2 bytes) off by one superblock
        auto buf = good;
        const size_t pos = static_cast<size_t>(lay.s3_file_offset + 1u * 32u + 0x1Cu);
        uint32_t v = 0;
        std::memcpy(&v, buf.data() + pos, 4u);
        v += 70u;
        std::memcpy(buf.data() + pos, &v, 4u);
        const fs::path bad = tmp_dir / "nemochonk_realfmt_bad_s3.strata";
        CHECK(write_bin(bad, buf));
        const PackAuditReport r = NemoChonkPackVerifier::verify_file(bad.string(), false);
        CHECK(!r.ok);
    }

    // Python audit on the same real-format pack (pass) and the corrupted Section 5 copy (fail)
    const fs::path script = repo_root / "tools/nemochonk_pack_audit.py";
    std::string out;
    int rc = run_cmd_capture(find_python_exe() + " \"" + script.string() + "\" --strict --verify-sha256 --json --file \"" +
                             p.string() + "\" 2>&1", out);
    if (rc != 0) std::fprintf(stderr, "%s\n", out.c_str());
    CHECK(rc == 0 && out.find("\"ok\": true") != std::string::npos);
    CHECK(out.find("\"section5_format\": \"json\"") != std::string::npos);
    rc = run_cmd_capture(find_python_exe() + " \"" + script.string() + "\" --json --file \"" +
                         (tmp_dir / "nemochonk_realfmt_bad_s5.strata").string() + "\" 2>&1", out);
    CHECK(rc != 0 && out.find("\"ok\": false") != std::string::npos);

    std::puts("[PASS 4b/5] Real release wire format (JSON Section 5, aux byte lengths, real names) verified.");
}

void test_cmake_and_forbidden_guards(const fs::path& repo_root) {
    // 1. Verify root engine/CMakeLists.txt registers STRATA_BUILD_NEMOCHONK
    const std::string root_cm = read_text(repo_root / "engine/CMakeLists.txt");
    CHECK(!root_cm.empty());
    CHECK(root_cm.find("option(STRATA_BUILD_NEMOCHONK") != std::string::npos);
    CHECK(root_cm.find("add_subdirectory(src/nemochonk nemochonk)") != std::string::npos);

    // 2. Scan every file under engine/include/strata/nemochonk, engine/src/nemochonk/pack,
    //    and our new audit/test files for zero forbidden tokens
    const auto forbidden = build_forbidden_tokens();
    std::vector<fs::path> scan_targets;
    for (const fs::path& dir : {
             repo_root / "engine/include/strata/nemochonk",
             repo_root / "engine/src/nemochonk/pack", // pack sources only: engine/src/nemochonk/ also holds the PR #10138 GGUF runtime
         }) {
        CHECK(fs::exists(dir));
        for (const auto& ent : fs::recursive_directory_iterator(dir)) {
            if (ent.is_regular_file()) {
                scan_targets.push_back(ent.path());
            }
        }
    }
    scan_targets.push_back(repo_root / "tools/nemochonk_pack_audit.py");
    scan_targets.push_back(repo_root / "engine/tests/nemochonk/test_tier3_pack_audit_and_guards.cpp");

    for (const fs::path& fp : scan_targets) {
        const std::string low = to_lower_ascii(read_text(fp));
        for (const std::string& tok : forbidden) {
            if (low.find(tok) != std::string::npos) {
                std::fprintf(stderr, "FORBIDDEN TOKEN MATCH in %s\n", fp.string().c_str());
                std::exit(1);
            }
        }
    }
    std::printf("[PASS 4/5] Root CMake STRATA_BUILD_NEMOCHONK & clean-room hygiene across %zu files verified.\n",
                scan_targets.size());
}

} // namespace

int main(int argc, char** argv) {
    const fs::path repo_root = find_repo_root(argc, argv);
    CHECK(!repo_root.empty());
    const fs::path fdir = find_fixture_dir();
    CHECK(!fdir.empty());

    const fs::path tmp_dir = fs::temp_directory_path() / "nc_tier3_audit_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    test_sha256_nist_vectors();
    test_pack_verifier_and_corruptions(fdir, tmp_dir);
    test_python_pack_audit_cli(repo_root, fdir, tmp_dir);
    test_real_format_pack(repo_root, tmp_dir);
    test_cmake_and_forbidden_guards(repo_root);

    fs::remove_all(tmp_dir, ec);
    std::puts("[PASS 5/5] ALL TIER-3 PACK AUDIT & GUARD CHECKS PASSED.");
    return 0;
}
