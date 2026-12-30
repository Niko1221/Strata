// tests/core/mongrelkv_test.cpp - Conformance, RoPE, security, sparse MKKV empty-SWA,
// Glimmer Radix isolation, Qwen4 MHSP SavedConversation round-trip, and Strata RAM/SSD/session isolation tests.
//
// Zero GPU required; runs under GCC Release (`cpu-check`) and Clang ASan+UBSan (`-Wall -Wextra -Werror`).

#include <mongrelkv.h>

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/core/mongrelkv.hpp"
#include "glimmer_kv_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace strata::core;

namespace {

int g_passed = 0;
int g_failed = 0;

void fail_check(const char* expr, int line, const std::string& detail = {}) {
    ++g_failed;
    std::fprintf(stderr, "FAIL [line %d]: %s%s%s\n", line, expr,
                 detail.empty() ? "" : " — ", detail.c_str());
}

#define T_CHECK(expr)                               \
    do {                                            \
        if (!(expr)) {                              \
            fail_check(#expr, __LINE__);            \
            return;                                 \
        }                                           \
    } while (0)

#define T_CHECK_MSG(expr, msg)                      \
    do {                                            \
        if (!(expr)) {                              \
            fail_check(#expr, __LINE__, (msg));     \
            return;                                 \
        }                                           \
    } while (0)

std::vector<uint8_t> read_raw_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool write_raw_file(const fs::path& p, const void* data, size_t len) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (len > 0) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    return static_cast<bool>(f);
}

std::string sha256_hex_of(const void* data, size_t len) {
    uint8_t d[MK_SHA256_BYTES];
    mk_sha256(reinterpret_cast<const uint8_t*>(data), len, d);
    char h[65];
    mk_hex_encode(d, MK_SHA256_BYTES, h);
    return std::string(h);
}

std::string resolve_conformance_dir(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--conformance") == 0) return argv[i + 1];
    }
    if (const char* env = std::getenv("MONGRELKV_CONFORMANCE_DIR"); env && *env) {
        if (fs::is_regular_file(fs::path(env) / "vectors.json")) return env;
    }
    // Relative sibling discovery (zero hardcoded local absolute paths).
    std::error_code ec;
    fs::path cur = fs::current_path(ec);
    for (int up = 0; up < 6 && !cur.empty(); ++up) {
        fs::path cand = cur / "mongrelkv" / "conformance";
        if (fs::is_regular_file(cand / "vectors.json", ec)) return cand.string();
        cand = cur.parent_path() / "mongrelkv" / "conformance";
        if (fs::is_regular_file(cand / "vectors.json", ec)) return cand.string();
        cur = cur.parent_path();
    }
    return {};
}

fs::path make_temp_dir(const char* tag) {
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec);
    for (int i = 0; i < 64; ++i) {
        fs::path cand = base / (std::string("strata_mk_") + tag + "_" +
                                std::to_string(static_cast<unsigned long>(::getpid())) + "_" + std::to_string(i));
        if (fs::create_directories(cand, ec)) return cand;
    }
    return {};
}

struct DirGuard {
    fs::path dir;
    ~DirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    }
};

// Lightweight substring extractor for conformance/vectors.json (only used in tests).
bool extract_json_str_after(const std::string& text, size_t from, const std::string& key,
                            std::string& val_out, size_t& end_pos) {
    const std::string pat = "\"" + key + "\"";
    const size_t kpos = text.find(pat, from);
    if (kpos == std::string::npos) return false;
    size_t p = text.find(':', kpos + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r')) ++p;
    if (p >= text.size() || text[p] != '"') return false;
    ++p;
    size_t q = p;
    while (q < text.size() && text[q] != '"') {
        if (text[q] == '\\' && q + 1 < text.size()) ++q;
        ++q;
    }
    if (q >= text.size()) return false;
    val_out = text.substr(p, q - p);
    end_pos = q + 1;
    return true;
}

bool extract_json_u64_after(const std::string& text, size_t from, const std::string& key, uint64_t& val_out) {
    const std::string pat = "\"" + key + "\"";
    const size_t kpos = text.find(pat, from);
    if (kpos == std::string::npos) return false;
    size_t p = text.find(':', kpos + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r')) ++p;
    char* ep = nullptr;
    val_out = std::strtoull(text.c_str() + p, &ep, 10);
    return ep > text.c_str() + p;
}

// ---- Group 1: All 11/11 positive conformance vectors ----

void test_conformance_positive(const fs::path& conf) {
    const auto vraw = read_raw_file(conf / "vectors.json");
    T_CHECK(!vraw.empty());
    const std::string vjson(vraw.begin(), vraw.end());

    const size_t pos_start = vjson.find("\"positive\"");
    const size_t rope_start = vjson.find("\"rope\"", pos_start);
    T_CHECK(pos_start != std::string::npos && rope_start != std::string::npos && rope_start > pos_start);
    const std::string pos_sec = vjson.substr(pos_start, rope_start - pos_start);

    size_t cursor = 0;
    int count = 0;
    while (true) {
        const size_t bpos = pos_sec.find("\"byte_len\"", cursor);
        if (bpos == std::string::npos) break;
        const size_t next_bpos = pos_sec.find("\"byte_len\"", bpos + 10);
        const std::string block = pos_sec.substr(bpos, next_bpos == std::string::npos ? std::string::npos : next_bpos - bpos);

        std::string rel_file, fmt, exp_sha;
        size_t e1 = 0;
        uint64_t exp_bytes = 0, exp_crc = 0;
        T_CHECK(extract_json_u64_after(block, 0, "byte_len", exp_bytes));
        T_CHECK(extract_json_u64_after(block, 0, "crc32", exp_crc));
        T_CHECK(extract_json_str_after(block, 0, "format", fmt, e1));
        T_CHECK(extract_json_str_after(block, 0, "path", rel_file, e1));
        T_CHECK(extract_json_str_after(block, 0, "sha256", exp_sha, e1));

        const auto bytes = read_raw_file(conf / rel_file);
        T_CHECK_MSG(bytes.size() == exp_bytes, rel_file);
        T_CHECK_MSG(mk_crc32(bytes.data(), bytes.size()) == static_cast<uint32_t>(exp_crc), rel_file);
        T_CHECK_MSG(sha256_hex_of(bytes.data(), bytes.size()) == exp_sha, rel_file);

        if (fmt == "MKKV") {
            mk_mkkv_page_t page{};
            T_CHECK_MSG(mk_mkkv_parse(bytes.data(), bytes.size(), 0, &page) == MK_OK, rel_file);
            mk_sha256_ctx_t hctx;
            mk_sha256_init(&hctx);
            for (size_t li = 0; li < page.n_layers; ++li) {
                const size_t ne = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * page.layers[li].head_dim;
                std::vector<float> kf(ne), vf(ne);
                T_CHECK_MSG(mk_mkkv_dequantize_layer(&page, li, kf.data(), vf.data(), ne) == MK_OK, rel_file);
                mk_sha256_update(&hctx, reinterpret_cast<const uint8_t*>(kf.data()), ne * sizeof(float));
                mk_sha256_update(&hctx, reinterpret_cast<const uint8_t*>(vf.data()), ne * sizeof(float));
            }
            uint8_t dig[MK_SHA256_BYTES];
            mk_sha256_final(&hctx, dig);
            char dhex[65];
            mk_hex_encode(dig, MK_SHA256_BYTES, dhex);
            std::string exp_deq;
            T_CHECK(extract_json_str_after(block, 0, "dequant_f32_le_sha256", exp_deq, e1));
            T_CHECK_MSG(std::string(dhex) == exp_deq, rel_file + " bit-exact FP32 dequant SHA-256");
            mk_mkkv_page_free(&page);
        } else if (fmt == "MHSP") {
            mk_mhsp_page_t page{};
            T_CHECK_MSG(mk_mhsp_decode(bytes.data(), bytes.size(), &page) == MK_OK, rel_file);
            T_CHECK_MSG(page.envelope.n_pos > 0 && page.n_layer_rows > 0, rel_file);
            std::string exp_ple;
            if (extract_json_str_after(block, 0, "ple_conv_f32_le_sha256", exp_ple, e1) && page.ple_conv) {
                T_CHECK_MSG(sha256_hex_of(page.ple_conv, page.ple_conv_len * sizeof(float)) == exp_ple, rel_file + " PLE SHA-256");
            }
            mk_mhsp_page_free(&page);
        } else if (fmt == "CHSP") {
            // CHSP decodes & validates cleanly (including NoPE rope_dim == 0), then fails closed UnsupportedArchitecture.
            mk_chsp_page_t page{};
            T_CHECK_MSG(mk_chsp_decode(bytes.data(), bytes.size(), &page) == MK_OK, rel_file);
            T_CHECK_MSG(page.header.rope_dim == 0, rel_file + " pure NoPE");
            std::string exp_lh;
            if (extract_json_str_after(block, 0, "last_hidden_f32_le_sha256", exp_lh, e1) && page.last_hidden) {
                T_CHECK_MSG(sha256_hex_of(page.last_hidden, page.last_hidden_len * sizeof(float)) == exp_lh,
                            rel_file + " last_hidden SHA-256");
            }
            mk_chsp_page_free(&page);
            std::string cerr;
            MongrelKvPolicy p;
            T_CHECK(mongrelkv_validate_chsp_fail_closed(bytes.data(), bytes.size(), p, cerr) ==
                    MongrelKvStatus::UnsupportedArchitecture);
        }
        ++count;
        cursor = bpos + 10;
    }
    T_CHECK(count == 11);
    ++g_passed;
}

// ---- Group 2: All negative conformance vectors from vectors.json + corrupt CRC32 ----

void test_conformance_negative(const fs::path& conf) {
    const auto vraw = read_raw_file(conf / "vectors.json");
    T_CHECK(!vraw.empty());
    const std::string vjson(vraw.begin(), vraw.end());
    const size_t neg_start = vjson.find("\"negative\"");
    const size_t neg_sec_start = vjson.find("\"negative_security\"", neg_start);
    T_CHECK(neg_start != std::string::npos && neg_sec_start != std::string::npos && neg_sec_start > neg_start);
    const std::string neg_sec = vjson.substr(neg_start, neg_sec_start - neg_start);

    int count = 0;
    size_t cursor = 0;
    while (true) {
        std::string rel_path;
        size_t end_p = 0;
        if (!extract_json_str_after(neg_sec, cursor, "path", rel_path, end_p)) break;
        cursor = end_p;
        const fs::path fpath = conf / rel_path;
        const std::string ext = fpath.extension().string();
        const auto bytes = read_raw_file(fpath);
        T_CHECK_MSG(!bytes.empty(), rel_path);
        if (ext == ".bin") {
            T_CHECK_MSG(mk_detect_format(bytes.data(), bytes.size()) == MK_FORMAT_UNKNOWN, rel_path);
        } else if (ext == ".mkkv") {
            mk_mkkv_page_t p{};
            const mk_status_t st = mk_mkkv_parse(bytes.data(), bytes.size(), 0, &p);
            T_CHECK_MSG(st != MK_OK, rel_path);
            mk_mkkv_page_free(&p);
            // Fail-closed helper must report InvalidRequest/SecurityViolation (NEVER UnsupportedArchitecture) on corrupt MKKV!
            std::string err;
            const auto wst = mongrelkv_validate_mkkv_fail_closed(bytes.data(), bytes.size(), err);
            T_CHECK_MSG(wst != MongrelKvStatus::Ok && wst != MongrelKvStatus::UnsupportedArchitecture, rel_path);
        } else if (ext == ".mhsp") {
            mk_mhsp_page_t p{};
            const mk_status_t st = mk_mhsp_decode(bytes.data(), bytes.size(), &p);
            T_CHECK_MSG(st != MK_OK, rel_path);
            mk_mhsp_page_free(&p);
        } else if (ext == ".chsp") {
            mk_chsp_page_t p{};
            const mk_status_t st = mk_chsp_decode(bytes.data(), bytes.size(), &p);
            T_CHECK_MSG(st != MK_OK, rel_path);
            mk_chsp_page_free(&p);
        } else {
            continue;
        }
        ++count;
    }
    T_CHECK_MSG(count >= 24, "expected >= 24 structural negative fixtures, got " + std::to_string(count));

    // Corrupt CRC32 fixture must be rejected with CRC mismatch by mk_verify_page_security.
    const auto corrupt_crc = read_raw_file(conf / "negative/mkkv_corrupt_crc32.mkkv");
    T_CHECK(!corrupt_crc.empty());
    mk_security_expectations_t exp{};
    exp.check_crc32 = 1;
    exp.expected_crc32 = 1280629799u;
    T_CHECK(mk_verify_page_security(corrupt_crc.data(), corrupt_crc.size(), &exp) == MK_ERR_CRC_MISMATCH);
    ++g_passed;
}

// ---- Group 3: All 3/3 FP64 RoPE vectors + unrotated tail bit-exactness + fail-closed guards ----

void test_conformance_rope(const fs::path& conf) {
    struct RopeCase {
        const char* name;
        mk_rope_style_t style;
        uint32_t n_vecs, head_dim, rot_dim;
        int64_t delta_pos;
        double freq_base, freq_scale;
    };
    const RopeCase cases[] = {
        {"gemma4_proportional_hd512_rd128_d64", MK_ROPE_PROPORTIONAL, 2, 512, 128, 64, 1000000.0, 1.0},
        {"neox_hd64_rd32_d16", MK_ROPE_NEOX, 2, 64, 32, 16, 10000.0, 1.0},
        {"norm_hd64_rd32_dneg8", MK_ROPE_NORM, 2, 64, 32, -8, 10000.0, 1.0},
    };
    for (const auto& c : cases) {
        const auto in_b = read_raw_file(conf / "rope" / (std::string(c.name) + "_in.f32"));
        const auto exp_b = read_raw_file(conf / "rope" / (std::string(c.name) + "_out.f32"));
        const size_t ne = static_cast<size_t>(c.n_vecs) * c.head_dim;
        T_CHECK_MSG(in_b.size() == ne * sizeof(float) && exp_b.size() == ne * sizeof(float), c.name);
        std::vector<float> k(ne), exp_k(ne), orig_k(ne);
        std::memcpy(k.data(), in_b.data(), in_b.size());
        std::memcpy(orig_k.data(), in_b.data(), in_b.size());
        std::memcpy(exp_k.data(), exp_b.data(), exp_b.size());

        mk_rope_params_t rp{};
        rp.style = c.style;
        rp.head_dim = c.head_dim;
        rp.rope_dim = c.rot_dim;
        rp.rope_base = c.freq_base;
        rp.freq_scale = c.freq_scale;
        T_CHECK_MSG(mk_rope_rebase_keys_f32(k.data(), c.n_vecs, c.delta_pos, &rp) == MK_OK, c.name);
        double max_abs = 0.0;
        for (size_t i = 0; i < ne; ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(k[i]) - static_cast<double>(exp_k[i])));
        }
        T_CHECK_MSG(max_abs < 1e-6, std::string(c.name) + " max_abs=" + std::to_string(max_abs));

        // Verify unrotated tail channels remain bit-exact!
        if (c.style == MK_ROPE_PROPORTIONAL) {
            const uint32_t half = c.head_dim / 2;
            const uint32_t half_rot = c.rot_dim / 2;
            for (uint32_t t = 0; t < c.n_vecs; ++t) {
                const float* row = k.data() + static_cast<size_t>(t) * c.head_dim;
                const float* orig = orig_k.data() + static_cast<size_t>(t) * c.head_dim;
                T_CHECK(std::memcmp(row + half_rot, orig + half_rot, (half - half_rot) * sizeof(float)) == 0);
                T_CHECK(std::memcmp(row + half + half_rot, orig + half + half_rot, (half - half_rot) * sizeof(float)) == 0);
            }
        } else {
            for (uint32_t t = 0; t < c.n_vecs; ++t) {
                const float* row = k.data() + static_cast<size_t>(t) * c.head_dim;
                const float* orig = orig_k.data() + static_cast<size_t>(t) * c.head_dim;
                T_CHECK(std::memcmp(row + c.rot_dim, orig + c.rot_dim, (c.head_dim - c.rot_dim) * sizeof(float)) == 0);
            }
        }
    }

    // Fail-closed RoPE guard: post-RoPE K-norm MUST be rejected!
    std::vector<float> dummy(128, 1.0f);
    mk_rope_params_t bad{};
    bad.style = MK_ROPE_NEOX;
    bad.head_dim = 128;
    bad.rope_dim = 64;
    bad.rope_base = 10000.0;
    bad.freq_scale = 1.0;
    bad.has_k_norm_after_rope = 1;
    T_CHECK(mk_rope_rebase_keys_f32(dummy.data(), 1, 5, &bad) != MK_OK);
    ++g_passed;
}

// ---- Group 4: Security, HMAC-SHA256, Provenance, POSIX Confinement & Salt Isolation ----

void test_security_and_filesystem(const fs::path& conf) {
    // 4a. Default-disabled policy fails closed immediately.
    {
        MongrelKvPolicy p_off;
        T_CHECK(!p_off.enabled());
        MongrelKvLoadRequest r;
        r.page_path = "security/bound_page.mkkv";
        MongrelKvLoadedPage lp;
        std::string err;
        T_CHECK(mongrelkv_load_and_verify(p_off, r, lp, err) == MongrelKvStatus::Disabled);
    }

    // 4b. Golden manifest HMAC verification + wrong key.
    {
        const auto mraw = read_raw_file(conf / "security/golden_manifest.json");
        T_CHECK(!mraw.empty());
        const char* key = "mindfall-hmac-golden-key";
        T_CHECK(mk_verify_manifest_json_hmac(mraw.data(), mraw.size(),
                                             reinterpret_cast<const uint8_t*>(key), std::strlen(key)) == MK_OK);
        const char* wrong = "wrong-hmac-key";
        T_CHECK(mk_verify_manifest_json_hmac(mraw.data(), mraw.size(),
                                             reinterpret_cast<const uint8_t*>(wrong), std::strlen(wrong)) == MK_ERR_HMAC_MISMATCH);
    }

    // 4c. Full bound provenance bundle (HMAC + .raw + combined checksum + system_prompt + vo_basis + is_oscar_rv_folded).
    {
        MongrelKvPolicy pol;
        pol.allowed_dirs.push_back(conf.string());
        pol.hmac_key = "mongrelkv-conformance-bundle-key";
        pol.require_hmac = true;
        pol.expected_system_prompt_sha256 = "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b";
        pol.require_system_prompt_sha256 = true;
        pol.expected_base_fingerprint = "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420";
        pol.require_base_fingerprint = true;
        pol.check_is_oscar_rv_folded = true;
        pol.expected_is_oscar_rv_folded = true;

        MongrelKvLoadRequest req;
        req.page_path = "security/bound_page.mkkv";
        req.tenant_id = "tenant-alpha";
        req.check_crc32 = true;
        req.expected_crc32 = 1280629799u;

        MongrelKvLoadedPage out;
        std::string err;
        T_CHECK_MSG(mongrelkv_load_and_verify(pol, req, out, err) == MongrelKvStatus::Ok, err);
        T_CHECK(out.format == MongrelKvFormat::Mkkv);
        T_CHECK(out.isolation_salt.rfind("mongrelkv:", 0) == 0);
        T_CHECK(out.isolation_tag != 0);

        // Wrong HMAC key -> SecurityViolation.
        MongrelKvPolicy bad_hmac = pol;
        bad_hmac.hmac_key = "wrong-hmac";
        T_CHECK(mongrelkv_load_and_verify(bad_hmac, req, out, err) == MongrelKvStatus::SecurityViolation);

        // Wrong is_oscar_rv_folded -> SecurityViolation.
        MongrelKvPolicy bad_fold = pol;
        bad_fold.expected_is_oscar_rv_folded = false;
        T_CHECK(mongrelkv_load_and_verify(bad_fold, req, out, err) == MongrelKvStatus::SecurityViolation);

        // Wrong system_prompt_sha256 -> SecurityViolation.
        MongrelKvPolicy bad_sp = pol;
        bad_sp.expected_system_prompt_sha256 = std::string(64, 'a');
        T_CHECK(mongrelkv_load_and_verify(bad_sp, req, out, err) == MongrelKvStatus::SecurityViolation);

        // Inline payload blocked when ANY of the 7 manifest_required flags is set!
        MongrelKvPolicy pol_inline;
        pol_inline.allow_inline_pages = true;
        pol_inline.require_base_fingerprint = true;
        MongrelKvLoadRequest ireq;
        ireq.is_inline = true;
        ireq.inline_bytes = read_raw_file(conf / "security/bound_page.mkkv");
        T_CHECK(mongrelkv_load_and_verify(pol_inline, ireq, out, err) == MongrelKvStatus::SecurityViolation);
    }

    // 4d. Manifest-less provenance bypass, non-boolean is_oscar_rv_folded, enable_thinking=true, missing .raw,
    //     POSIX traversal, leaf/intra/dir symlinks, and FIFO named pipe!
    {
        DirGuard dg{make_temp_dir("sec")};
        T_CHECK(!dg.dir.empty());
        const fs::path allow = dg.dir / "allow";
        const fs::path outside = dg.dir / "outside";
        fs::create_directories(allow / "sub");
        fs::create_directories(outside);

        const auto page_b = read_raw_file(conf / "security/bound_page.mkkv");
        T_CHECK(write_raw_file(allow / "bare.mkkv", page_b.data(), page_b.size()));
        T_CHECK(write_raw_file(allow / "sub/real.mkkv", page_b.data(), page_b.size()));
        T_CHECK(write_raw_file(outside / "secret.mkkv", page_b.data(), page_b.size()));

        // Strict boolean rejection: is_oscar_rv_folded: 1 (integer) and enable_thinking: true
        T_CHECK(write_raw_file(allow / "bad_bool.mkkv", page_b.data(), page_b.size()));
        const std::string bad_bool_m =
            "{\"base_fingerprint\":{\"schema\":\"mindfall.base_vo_fingerprint.v1\","
            "\"vo_basis_sha256\":\"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420\","
            "\"is_oscar_rv_folded\":1}}";
        T_CHECK(write_raw_file(allow / "bad_bool.manifest.json", bad_bool_m.data(), bad_bool_m.size()));

        T_CHECK(write_raw_file(allow / "think.mkkv", page_b.data(), page_b.size()));
        const std::string think_m = "{\"enable_thinking\":true}";
        T_CHECK(write_raw_file(allow / "think.manifest.json", think_m.data(), think_m.size()));

        // Missing .raw sidecar when manifest declares checksum
        T_CHECK(write_raw_file(allow / "no_raw.mkkv", page_b.data(), page_b.size()));
        const std::string noraw_m = "{\"checksum\":\"" + std::string(64, '0') + "\"}";
        T_CHECK(write_raw_file(allow / "no_raw.manifest.json", noraw_m.data(), noraw_m.size()));

#if defined(__unix__) || defined(__APPLE__)
        std::error_code ec;
        fs::create_symlink(outside / "secret.mkkv", allow / "leaf_link.mkkv", ec);
        T_CHECK(!ec);
        fs::create_symlink(allow / "sub/real.mkkv", allow / "intra_link.mkkv", ec);
        T_CHECK(!ec);
        fs::create_symlink(outside, allow / "dir_link", ec);
        T_CHECK(!ec);
        T_CHECK(::mkfifo((allow / "pipe.mkkv").c_str(), 0600) == 0);
#endif

        MongrelKvPolicy pol;
        pol.allowed_dirs.push_back(allow.string());

        MongrelKvLoadedPage out;
        std::string err;
        for (const char* bad_path : {
                 "../outside/secret.mkkv",
                 "/etc/passwd",
                 "bad_bool.mkkv",
                 "think.mkkv",
                 "no_raw.mkkv",
#if defined(__unix__) || defined(__APPLE__)
                 "leaf_link.mkkv",
                 "intra_link.mkkv",
                 "dir_link/secret.mkkv",
                 "pipe.mkkv",
#endif
             }) {
            MongrelKvLoadRequest r;
            r.page_path = bad_path;
            T_CHECK_MSG(mongrelkv_load_and_verify(pol, r, out, err) == MongrelKvStatus::SecurityViolation,
                        std::string("expected SecurityViolation for ") + bad_path);
        }

        // Manifest-less provenance bypass fails closed when policy requires base_fingerprint!
        pol.require_base_fingerprint = true;
        MongrelKvLoadRequest r_bare;
        r_bare.page_path = "bare.mkkv";
        T_CHECK(mongrelkv_load_and_verify(pol, r_bare, out, err) == MongrelKvStatus::SecurityViolation);

        // [P0-2] Unsigned top-level aliases (vo_basis_sha256, is_oscar_rv_folded, payload_crc32),
        // string base_fingerprint, unknown keys, and untrusted page-dir mindfall_base_fingerprint.json MUST fail closed!
        const auto m_bfp_json = read_raw_file(conf / "security/mindfall_base_fingerprint.json");
        T_CHECK(!m_bfp_json.empty());
        T_CHECK(write_raw_file(allow / "mindfall_base_fingerprint.json", m_bfp_json.data(), m_bfp_json.size()));

        const auto write_manifest_case = [&](const char* stem, const std::string& mjson) {
            T_CHECK(write_raw_file(allow / (std::string(stem) + ".mkkv"), page_b.data(), page_b.size()));
            T_CHECK(write_raw_file(allow / (std::string(stem) + ".manifest.json"), mjson.data(), mjson.size()));
        };
        write_manifest_case("alias_vo",
            "{\"vo_basis_sha256\":\"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420\"}");
        write_manifest_case("alias_fold", "{\"is_oscar_rv_folded\":true}");
        write_manifest_case("str_bfp",
            "{\"base_fingerprint\":\"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420\"}");
        write_manifest_case("dup_key", "{\"enable_thinking\":false,\"enable_thinking\":true}");
        write_manifest_case("dup_key_esc", "{\"enable_thinking\":false,\"\\u0065nable_thinking\":true}");
        write_manifest_case("no_bfp_with_dir_file", "{\"enable_thinking\":false}");
        write_manifest_case("space file", "{\"enable_thinking\":false}");

        MongrelKvPolicy pol_check;
        pol_check.allowed_dirs.push_back(allow.string());
        for (const char* bad_case : {"alias_vo.mkkv", "alias_fold.mkkv", "str_bfp.mkkv",
                                     "dup_key.mkkv", "dup_key_esc.mkkv", "space file.mkkv",
                                     "x.mkkv ckpt=1", "x.mkkv\n"}) {
            MongrelKvLoadRequest r;
            r.page_path = bad_case;
            T_CHECK_MSG(mongrelkv_load_and_verify(pol_check, r, out, err) == MongrelKvStatus::SecurityViolation,
                        std::string("expected SecurityViolation for ") + bad_case);
        }
        // Page-dir mindfall_base_fingerprint.json MUST NOT satisfy require_base_fingerprint!
        pol_check.require_base_fingerprint = true;
        pol_check.expected_base_fingerprint = "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420";
        {
            MongrelKvLoadRequest r;
            r.page_path = "no_bfp_with_dir_file.mkkv";
            T_CHECK(mongrelkv_load_and_verify(pol_check, r, out, err) == MongrelKvStatus::SecurityViolation);
        }

        // [P0-2] Trusted serving model-dir mindfall_base_fingerprint.json helper:
        // loads cleanly, tightens policy, rejects conflicts and symlinks!
        {
            const fs::path model_dir = dg.dir / "trusted_model";
            fs::create_directories(model_dir);
            T_CHECK(write_raw_file(model_dir / "mindfall_base_fingerprint.json", m_bfp_json.data(), m_bfp_json.size()));
            MongrelKvPolicy mp;
            T_CHECK_MSG(mongrelkv_apply_model_dir_base_fingerprint(model_dir.string(), mp, err) == MongrelKvStatus::Ok, err);
            T_CHECK(mp.require_base_fingerprint);
            T_CHECK(mp.expected_base_fingerprint == "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420");
            T_CHECK(mp.check_is_oscar_rv_folded && mp.expected_is_oscar_rv_folded);

            MongrelKvPolicy mp_conflict;
            mp_conflict.expected_base_fingerprint = std::string(64, 'a');
            T_CHECK(mongrelkv_apply_model_dir_base_fingerprint(model_dir.string(), mp_conflict, err) ==
                    MongrelKvStatus::SecurityViolation);

#if defined(__unix__) || defined(__APPLE__)
            const fs::path bad_model_dir = dg.dir / "sym_model";
            fs::create_directories(bad_model_dir);
            std::error_code ec2;
            fs::create_symlink(model_dir / "mindfall_base_fingerprint.json",
                               bad_model_dir / "mindfall_base_fingerprint.json", ec2);
            T_CHECK(!ec2);
            MongrelKvPolicy mp_sym;
            T_CHECK(mongrelkv_apply_model_dir_base_fingerprint(bad_model_dir.string(), mp_sym, err) ==
                    MongrelKvStatus::SecurityViolation);
#endif
        }

        // [P0-3] Mandatory Page-Digest Binding on HMAC: validly signed manifest with empty content_hash/checksum
        // (conformance security/unbound_hmac_manifest.json) MUST fail closed!
        if (fs::is_regular_file(conf / "security/unbound_hmac_manifest.json")) {
            const auto ub_m = read_raw_file(conf / "security/unbound_hmac_manifest.json");
            const auto raw_b = read_raw_file(conf / "security/bound_page.raw");
            T_CHECK(write_raw_file(allow / "unbound.mkkv", page_b.data(), page_b.size()));
            T_CHECK(write_raw_file(allow / "unbound.raw", raw_b.data(), raw_b.size()));
            T_CHECK(write_raw_file(allow / "unbound.manifest.json", ub_m.data(), ub_m.size()));
            MongrelKvPolicy pol_ub;
            pol_ub.allowed_dirs.push_back(allow.string());
            pol_ub.hmac_key = "mongrelkv-conformance-bundle-key";
            pol_ub.require_hmac = true;
            MongrelKvLoadRequest r_ub;
            r_ub.page_path = "unbound.mkkv";
            T_CHECK(mongrelkv_load_and_verify(pol_ub, r_ub, out, err) == MongrelKvStatus::SecurityViolation);
        }

        // [P0-6] captured_token_origin enforcement on hybrid (MHSP) and local-SWA MKKV (fa_plus_22):
        {
            const auto mhsp_b = read_raw_file(conf / "positive/mhsp_v1.mhsp");
            const auto local_mkkv_b = read_raw_file(conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
            T_CHECK(write_raw_file(allow / "hyb_orig.mhsp", mhsp_b.data(), mhsp_b.size()));
            const std::string hyb_m = "{\"captured_token_origin\":42}";
            T_CHECK(write_raw_file(allow / "hyb_orig.manifest.json", hyb_m.data(), hyb_m.size()));
            T_CHECK(write_raw_file(allow / "swa_orig.mkkv", local_mkkv_b.data(), local_mkkv_b.size()));
            const std::string swa_m = "{\"captured_token_origin\":10}";
            T_CHECK(write_raw_file(allow / "swa_orig.manifest.json", swa_m.data(), swa_m.size()));

            MongrelKvPolicy pol_orig;
            pol_orig.allowed_dirs.push_back(allow.string());
            MongrelKvLoadRequest rh;
            rh.page_path = "hyb_orig.mhsp";
            T_CHECK(mongrelkv_load_and_verify(pol_orig, rh, out, err) == MongrelKvStatus::SecurityViolation);

            MongrelKvLoadRequest rs;
            rs.page_path = "swa_orig.mkkv";
            rs.pos_offset = 0; // delta_pos = 0 - 10 = -10 != 0 -> MUST fail closed!
            T_CHECK(mongrelkv_load_and_verify(pol_orig, rs, out, err) == MongrelKvStatus::InvalidRequest);
        }
    }

    // 4e. [P1-4] Exact normative spec/SECURITY.md §5 cache salt golden vector, order sensitivity, NUL rejection, & escaping.
    {
        const std::string golden = mongrelkv_compute_cache_salt(
            "tenant-alpha",
            128,
            "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            {
                "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
                "0101010101010101010101010101010101010101010101010101010101010101",
            });
        T_CHECK_MSG(golden == "mongrelkv:c4a4c0bd7c72bfb93c9de369c2dfae91d44f57a085fcec3b58ab686396794ed6",
                    "salt mismatch: got " + golden);
        // Order sensitivity: swapping page_sha256 order MUST produce a different salt!
        const std::string swapped = mongrelkv_compute_cache_salt(
            "tenant-alpha",
            128,
            "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            {
                "0101010101010101010101010101010101010101010101010101010101010101",
                "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
            });
        T_CHECK(!swapped.empty() && swapped != golden);
        // Embedded NUL byte MUST be rejected!
        std::string nul_tenant("abc", 3);
        nul_tenant.push_back('\0');
        nul_tenant += "def";
        T_CHECK(mongrelkv_compute_cache_salt(nul_tenant, 0, "", "", {"aa"}).empty());
        T_CHECK(mongrelkv_compute_cache_salt("t", -1, "", "", {"aa"}).empty());
    }
    T_CHECK(mongrelkv_escape_standard_salt("mongrelkv:forged") == "standard:mongrelkv:forged");
    T_CHECK(mongrelkv_escape_standard_salt("tenant-normal") == "tenant-normal");
    ++g_passed;
}

// ---- Group 5: Sparse Global-Only MKKV Hydration + Empty-SWA Semantics + Glimmer Radix Isolation ----

void test_sparse_mkkv_empty_swa_and_glimmer_isolation(const fs::path& conf) {
    const auto mkkv_b = read_raw_file(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    T_CHECK(!mkkv_b.empty());

    // Build hybrid SWA + Global cache matching the vector's global layer IDs (5, 11, 17, 23; head_dim=512)
    // interleaved with local SWA layers (0, 6, 12; head_dim=256) — matching Bolt/Muse-Glimmer hybrid topology!
    std::vector<SparseLayerConfig> cfgs;
    for (uint16_t lid : {uint16_t{0}, uint16_t{6}, uint16_t{12}}) {
        cfgs.push_back({lid, /*is_global=*/false, /*n_kv_heads=*/2, /*head_dim=*/256, /*swa_window=*/128});
    }
    for (uint16_t lid : {uint16_t{5}, uint16_t{11}, uint16_t{17}, uint16_t{23}}) {
        cfgs.push_back({lid, /*is_global=*/true, /*n_kv_heads=*/2, /*head_dim=*/512, /*swa_window=*/0});
    }

    SparseGlobalKvCache cache(cfgs, /*max_tokens=*/128);

    // Seed prior-tenant garbage into SWA layer 0 across [0, 8) to prove scrubbing!
    {
        auto& l0 = cache.mutable_layers()[0];
        std::fill(l0.k.begin(), l0.k.begin() + 8 * 512, 42.0f);
        std::fill(l0.v.begin(), l0.v.begin() + 8 * 512, -99.0f);
        for (int i = 0; i < 8; ++i) l0.populated[static_cast<size_t>(i)] = 1u;
    }

    // Set up Muse-Glimmer SharedKvPageCore with 2 slots: slot 0 = standard text, slot 1 = MongrelKV!
    strata::glimmer::SharedKvPageCore pool;
    pool.init(/*n_pages=*/32, /*n_slots=*/2, /*max_pages_slot=*/8, /*ps=*/4);
    std::vector<int32_t> std_toks = {10, 20, 30, 40, 50, 60, 70, 80};
    T_CHECK(pool.prepare_write(0, 0, 8).ok);
    T_CHECK(pool.publish_radix_prefix(0, std_toks.data(), 8) == 2);

    SparseRopeConfig rope;
    rope.style = SparseRopeStyle::Gemma4Proportional;
    rope.head_dim = 512;
    rope.rot_dim = 128;
    rope.freq_base = 1000000.0;
    rope.freq_scale = 1.0;

    const std::string salt = mongrelkv_compute_cache_salt(
        "tenant-g", 0, "", "", {sha256_hex_of(mkkv_b.data(), mkkv_b.size())});
    std::string err;
    T_CHECK_MSG(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), /*pos_offset=*/0, /*captured_origin=*/0,
                                   rope, salt, /*strict_bolt=*/true, err, &pool, /*glimmer_slot=*/1) == MongrelKvStatus::Ok,
                err);

    // Check Glimmer Radix cache isolation on slot 1!
    T_CHECK(pool.is_slot_isolated(1));
    T_CHECK(!pool.is_slot_isolated(0));
    T_CHECK(pool.prepare_write(1, 0, 8).ok);
    T_CHECK(pool.publish_radix_prefix(1, std_toks.data(), 8) == 0);         // NEVER publishes into text radix cache!
    T_CHECK(pool.match_and_bind_radix_prefix(1, std_toks.data(), 8) == 0);  // NEVER aliases standard text radix entries!
    int64_t shared_p = 0;
    T_CHECK(!pool.share_prefix(1, 0, 8, shared_p, err));                    // NEVER shares across isolated boundary!
    T_CHECK(!pool.share_prefix(0, 1, 8, shared_p, err));

    // Check prior-tenant SWA data in [0, 4) was scrubbed to 0 and marked unpopulated!
    const uint32_t n_hyd = cache.seq_len();
    T_CHECK(n_hyd == 4u);
    {
        const auto& l0 = cache.layers()[0];
        for (uint32_t p = 0; p < n_hyd; ++p) {
            T_CHECK(l0.populated[p] == 0u);
            for (size_t i = 0; i < 512; ++i) {
                T_CHECK(l0.k[static_cast<size_t>(p) * 512 + i] == 0.0f);
                T_CHECK(l0.v[static_cast<size_t>(p) * 512 + i] == 0.0f);
            }
        }
    }

    // Append 1 suffix continuation token at pos = n_hyd (4) across ALL layers.
    for (const auto& l : cache.layers()) {
        const size_t stride = static_cast<size_t>(l.cfg.n_kv_heads) * l.cfg.head_dim;
        std::vector<float> suf_k(stride, 0.25f), suf_v(stride, 7.5f);
        T_CHECK(cache.append_token_kv(l.cfg.layer_id, suf_k.data(), suf_v.data(), stride));
    }
    cache.advance_seq_len(n_hyd + 1);

    // SWA layer 0 visible_positions(query_pos=4) MUST be ONLY {4} (skipping [0,4)) -> ZERO softmax denominator dilution!
    const auto swa_vis = cache.visible_positions(0, 4);
    T_CHECK(swa_vis.size() == 1 && swa_vis[0] == 4);
    std::vector<float> q(256, 1.0f), out_swa;
    T_CHECK(cache.attend_head(0, 0, 4, q.data(), out_swa, err));
    for (float x : out_swa) {
        T_CHECK(std::fabs(x - 7.5f) < 1e-5f); // Exact 1.0 softmax weight on pos 4, ZERO dilution from skipped [0,4)!
    }

    // Global layer 5 visible_positions(query_pos=4) MUST include hydrated prefix {0, 1, 2, 3} + suffix {4}!
    const auto glob_vis = cache.visible_positions(5, 4);
    T_CHECK(glob_vis.size() == 5 && glob_vis[0] == 0 && glob_vis[4] == 4);

    // Two-phase atomicity: rejected post-RoPE K-norm rebase must leave live cache completely untouched!
    SparseRopeConfig bad_rope = rope;
    bad_rope.post_rope_k_norm = true;
    const auto before_k5 = cache.layers()[3].k;
    T_CHECK(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), /*pos_offset=*/10, /*captured_origin=*/0,
                               bad_rope, salt, false, err) == MongrelKvStatus::UnsupportedArchitecture);
    T_CHECK(cache.layers()[3].k == before_k5);
    T_CHECK(cache.seq_len() == n_hyd + 1);

    // [P1-1] Reused cache holding prior-tenant SWA data in [0, 4) hydrated at pos_offset=4 with new tenant salt
    // MUST scrub [0, 4) in SWA layers so vis_count == 0 (ZERO prior-tenant SWA leakage!).
    {
        auto& l0 = cache.mutable_layers()[0];
        std::fill(l0.k.begin(), l0.k.begin() + 8 * 512, 77.0f);
        std::fill(l0.v.begin(), l0.v.begin() + 8 * 512, -88.0f);
        for (int i = 0; i < 8; ++i) l0.populated[static_cast<size_t>(i)] = 1u;

        const std::string salt2 = mongrelkv_compute_cache_salt(
            "tenant-h", 4, "", "", {sha256_hex_of(mkkv_b.data(), mkkv_b.size())});
        T_CHECK_MSG(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), /*pos_offset=*/4, /*captured_origin=*/0,
                                       rope, salt2, /*strict_bolt=*/true, err) == MongrelKvStatus::Ok, err);
        T_CHECK(cache.visible_positions(0, 7).empty());
        for (size_t i = 0; i < 8; ++i) T_CHECK(cache.layers()[0].populated[i] == 0u);
        for (size_t i = 0; i < 8 * 512; ++i) {
            T_CHECK(cache.layers()[0].k[i] == 0.0f);
            T_CHECK(cache.layers()[0].v[i] == 0.0f);
        }
    }

    // [P1-1] rot_dim == 0 means NoPE (MUST NOT coerce 0 to head_dim!).
    {
        SparseGlobalKvCache c_nope0(cfgs, 64), c_nope_ref(cfgs, 64);
        SparseRopeConfig r0 = rope;
        r0.rot_dim = 0; // NoPE even though style == Gemma4Proportional!
        SparseRopeConfig r_none = rope;
        r_none.style = SparseRopeStyle::None;
        r_none.rot_dim = 0;
        T_CHECK(c_nope0.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), 12, 0, r0, "mongrelkv:a", true, err) == MongrelKvStatus::Ok);
        T_CHECK(c_nope_ref.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), 12, 0, r_none, "mongrelkv:a", true, err) == MongrelKvStatus::Ok);
        T_CHECK(c_nope0.layers()[3].k == c_nope_ref.layers()[3].k);
    }

    // [P1-1] Symmetric is_global check: local-SWA MKKV layer targeting a global cache layer MUST fail closed!
    {
        const auto local_b = read_raw_file(conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
        std::vector<SparseLayerConfig> bad_cfgs;
        for (uint16_t lid : {uint16_t{5}, uint16_t{11}, uint16_t{17}, uint16_t{23}}) {
            bad_cfgs.push_back({lid, true, 2, 512, 0});
        }
        bad_cfgs.push_back({22, /*is_global=*/true, 2, 256, 0}); // Wrong: layer 22 in page is local SWA!
        SparseGlobalKvCache bad_cache(bad_cfgs, 64);
        T_CHECK(bad_cache.hydrate_mkkv(local_b.data(), local_b.size(), 0, 0, rope, "mongrelkv:b", false, err) ==
                MongrelKvStatus::UnsupportedArchitecture);
    }

    // [P1-1] Overflow guard on pos_offset + n_tokens!
    T_CHECK(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), std::numeric_limits<int64_t>::max(), 0,
                               rope, salt, false, err) == MongrelKvStatus::InvalidRequest);
    T_CHECK(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), 126, 0,
                               rope, salt, false, err) == MongrelKvStatus::CapacityExceeded);
    ++g_passed;
}

// ---- Group 6: Native MHSP v1/v2 <-> Strata SavedConversation + RAM/SSD/Session-File Isolation ----

void test_mhsp_saved_conversation_and_strata_cache_isolation(const fs::path& conf) {
    // Decode all 3 MHSP conformance vectors into Strata SavedConversation & round-trip!
    for (const char* rel : {"positive/mhsp_v1.mhsp",
                            "positive/mhsp_v2_int8_g32.mhsp",
                            "positive/mhsp_v2_bf16.mhsp"}) {
        const auto wire = read_raw_file(conf / rel);
        T_CHECK_MSG(!wire.empty(), rel);
        mk_mhsp_page_t raw{};
        T_CHECK_MSG(mk_mhsp_decode(wire.data(), wire.size(), &raw) == MK_OK, rel);

        strata::bridge::HybridGeometry geom{};
        geom.n_layers = raw.header.n_layers;
        geom.n_gdn = raw.header.n_gdn;
        geom.n_qsa = raw.header.n_qsa;
        geom.gdn_hk = raw.header.gdn_nk;
        geom.gdn_hv = raw.header.gdn_nv;
        geom.gdn_dk = raw.header.gdn_dk;
        geom.gdn_dv = raw.header.gdn_dv;
        geom.conv_channels = 2u * raw.header.gdn_nk * raw.header.gdn_dk + raw.header.gdn_nv * raw.header.gdn_dv;
        geom.conv_hist = raw.header.gdn_dconv - 1u;
        geom.qsa_kv_heads = raw.header.n_kv_heads;
        geom.qsa_head_dim = raw.header.head_dim;
        geom.idx_dim = raw.header.idx_hd;
        geom.idx_block = raw.header.idx_kpool ? raw.header.idx_kpool : 4u;
        geom.d_embed = raw.header.hidden;
        geom.vocab = raw.header.vocab;
        // [P0-1] Exact Strata NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE and NG_HC_DIM = hc * hidden!
        geom.ple_hist = (raw.header.ple_conv_k > 1u && raw.header.ple_ngram > 0u)
                            ? ((raw.header.ple_conv_k - 1u) * raw.header.ple_ngram)
                            : 9u;
        geom.qsa_interval = geom.n_qsa ? (geom.n_layers / geom.n_qsa) : 4u;

        const uint32_t orig_ple_conv_k = raw.header.ple_conv_k;
        const uint32_t orig_ple_ngram = raw.header.ple_ngram;
        const uint32_t orig_hc = raw.header.hc;
        const uint32_t orig_hc_dim = orig_hc * raw.header.hidden;
        std::vector<float> orig_ple_conv;
        if (raw.ple_conv && raw.ple_conv_len > 0) {
            orig_ple_conv.assign(raw.ple_conv, raw.ple_conv + raw.ple_conv_len);
        }

        char mhex[65], thex[65], ahex[65];
        mk_hex_encode(raw.envelope.model_fingerprint, 32, mhex);
        mk_hex_encode(raw.envelope.tokenizer_fingerprint, 32, thex);
        mk_hex_encode(raw.envelope.adapter_fingerprint, 32, ahex);
        const uint8_t orig_kv_type = raw.header.kv_type;
        uint8_t mfp[32], tfp[32], afp[32];
        std::memcpy(mfp, raw.envelope.model_fingerprint, 32);
        std::memcpy(tfp, raw.envelope.tokenizer_fingerprint, 32);
        std::memcpy(afp, raw.envelope.adapter_fingerprint, 32);
        mk_mhsp_page_free(&raw);

        MongrelKvPolicy pol;
        pol.expected_model_fingerprint = mhex;
        pol.expected_tokenizer_fingerprint = thex;
        pol.expected_adapter_fingerprint = ahex;

        // Mismatched model fingerprint MUST fail closed with SecurityViolation & leave target untouched!
        SavedConversation conv;
        conv.live.ids = {999};
        Qwen4MhspHydrationMeta meta;
        std::string err;
        {
            MongrelKvPolicy bad_pol = pol;
            bad_pol.expected_model_fingerprint = std::string(64, 'f');
            T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                        wire.data(), wire.size(), geom, Qwen4MhspOptions{}, 0, bad_pol,
                        "mongrelkv:test", conv, meta, err) == MongrelKvStatus::SecurityViolation);
            T_CHECK(conv.live.ids == std::vector<int32_t>({999})); // atomic rollback!
        }

        // Non-zero pos_offset on MHSP fails closed with InvalidRequest!
        T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                    wire.data(), wire.size(), geom, Qwen4MhspOptions{}, 4, pol,
                    "mongrelkv:test", conv, meta, err) == MongrelKvStatus::InvalidRequest);

        // [P0-1] Valid hydration WITH explicit opts.ple_hc_dim = hc * hidden (matching generate.cpp!)
        // AND verify_prefix_token_sha256 = true!
        const std::string salt = mongrelkv_compute_cache_salt(
            "tenant-q4", 0, "", "", {sha256_hex_of(wire.data(), wire.size())});
        Qwen4MhspOptions opts;
        opts.gdn_state_row_head_col = true;
        opts.gdn_pairing_tiled = true;
        opts.ple_hc_dim = orig_hc_dim;
        opts.ple_conv_k = orig_ple_conv_k;
        opts.ple_ngram = orig_ple_ngram;
        opts.has_mtp = false;
        opts.verify_prefix_token_sha256 = true;
        T_CHECK_MSG(mongrelkv_mhsp_to_saved_conversation(
                        wire.data(), wire.size(), geom, opts, 0, pol, salt, conv, meta, err) == MongrelKvStatus::Ok,
                    std::string(rel) + ": " + err);
        T_CHECK(conv.mongrel_kv_isolated);
        T_CHECK(conv.cache_isolation_tag == mongrelkv_isolation_tag(salt));
        T_CHECK(conv.live.ids.size() == meta.n_pos);
        T_CHECK(conv.kv.size() == geom.n_qsa);
        T_CHECK(meta.ple_conv_k == orig_ple_conv_k && meta.ple_ngram == orig_ple_ngram && meta.hc == orig_hc);

        // [P0-1] Verify exact [ple_hist, hc_dim] -> Strata [hc_dim, ple_hist] transpose element-by-element!
        T_CHECK(conv.live.ple.size() == orig_ple_conv.size() * sizeof(float));
        std::vector<float> got_ple(orig_ple_conv.size());
        std::memcpy(got_ple.data(), conv.live.ple.data(), conv.live.ple.size());
        for (uint32_t ch = 0; ch < orig_hc_dim; ++ch) {
            for (uint32_t r = 0; r < geom.ple_hist; ++r) {
                T_CHECK(got_ple[static_cast<size_t>(ch) * geom.ple_hist + r] ==
                        orig_ple_conv[static_cast<size_t>(r) * orig_hc_dim + ch]);
            }
        }

        // [P0-1] Mismatched ple_hist or ple_hc_dim MUST fail closed UnsupportedArchitecture!
        {
            strata::bridge::HybridGeometry bad_g = geom;
            bad_g.ple_hist = geom.ple_hist + 1u;
            SavedConversation ignored;
            Qwen4MhspHydrationMeta imeta;
            T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                        wire.data(), wire.size(), bad_g, opts, 0, pol, salt, ignored, imeta, err) ==
                    MongrelKvStatus::UnsupportedArchitecture);
        }
        // [P1-3] Mismatched idx_block vs header.idx_kpool / pool_stride MUST fail closed UnsupportedArchitecture!
        {
            strata::bridge::HybridGeometry bad_g = geom;
            bad_g.idx_block = geom.idx_block + 1u;
            SavedConversation ignored;
            Qwen4MhspHydrationMeta imeta;
            T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                        wire.data(), wire.size(), bad_g, opts, 0, pol, salt, ignored, imeta, err) ==
                    MongrelKvStatus::UnsupportedArchitecture);
        }
        // [P1-3] Missing MK_MHSP_PRESENCE_INDEXER on a QSA layer with idx_dim > 0 MUST fail closed InvalidRequest!
        {
            SavedConversation no_idx_conv;
            no_idx_conv.live = conv.live;
            no_idx_conv.live.tails.clear(); // causes exporter to omit MK_MHSP_PRESENCE_INDEXER
            no_idx_conv.kv.resize(conv.kv.size());
            for (size_t i = 0; i < conv.kv.size(); ++i) {
                no_idx_conv.kv[i].format = conv.kv[i].format;
                no_idx_conv.kv[i].cells = conv.kv[i].cells;
                no_idx_conv.kv[i].heads = conv.kv[i].heads;
                no_idx_conv.kv[i].head_dim = conv.kv[i].head_dim;
                no_idx_conv.kv[i].page_size = conv.kv[i].page_size;
                no_idx_conv.kv[i].idx_dim = conv.kv[i].idx_dim;
                std::vector<uint8_t> kb(conv.kv[i].k.size()), vb(conv.kv[i].v.size());
                T_CHECK(conv.kv[i].k.read(kb.data(), 0, kb.size()));
                T_CHECK(conv.kv[i].v.read(vb.data(), 0, vb.size()));
                no_idx_conv.kv[i].k.resize(kb.size());
                no_idx_conv.kv[i].k.visit(0, kb.size(), [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, kb.data() + at, n); return true;
                });
                no_idx_conv.kv[i].v.resize(vb.size());
                no_idx_conv.kv[i].v.visit(0, vb.size(), [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, vb.data() + at, n); return true;
                });
            }
            std::vector<uint8_t> wire_no_idx;
            if (mongrelkv_saved_conversation_to_mhsp(
                    no_idx_conv, geom, opts, orig_kv_type, 0, mfp, tfp, afp,
                    meta.last_h_nextn, wire_no_idx, err) == MongrelKvStatus::Ok) {
                SavedConversation ignored;
                Qwen4MhspHydrationMeta imeta;
                T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                            wire_no_idx.data(), wire_no_idx.size(), geom, opts, 0, pol, salt, ignored, imeta, err) ==
                        MongrelKvStatus::InvalidRequest);
            }
        }
        // Verify exact Strata paged layout: cells padded to page_size (4), pooled_rows includes moving spare row (+1)!
        const int64_t expected_cells = ((static_cast<int64_t>(meta.n_pos) + 3) / 4) * 4;
        const int64_t expected_pooled = static_cast<int64_t>(meta.n_pos / geom.idx_block) + 1;
        T_CHECK(conv.kv[0].format == 0);
        T_CHECK(conv.kv[0].cells == expected_cells);
        T_CHECK(conv.kv[0].page_size == 4);
        T_CHECK(conv.kv[0].pooled_rows == expected_pooled);
        T_CHECK(conv.kv[0].k.size() == static_cast<size_t>(expected_cells) * geom.qsa_kv_heads * geom.qsa_head_dim * 2u);

        // Unsupported runtime KV format (e.g. Q4_0 = 2) MUST fail closed with UnsupportedArchitecture!
        {
            Qwen4MhspOptions bad_kv = opts;
            bad_kv.target_kv_format = 2;
            SavedConversation ignored;
            Qwen4MhspHydrationMeta imeta;
            T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                        wire.data(), wire.size(), geom, bad_kv, 0, pol, salt, ignored, imeta, err) ==
                    MongrelKvStatus::UnsupportedArchitecture);
        }
        // Strata --kv int8 (format=1, 64-element groups) hydration when head_dim % 64 == 0 (fail-closed otherwise)!
        {
            Qwen4MhspOptions q8_opts = opts;
            q8_opts.target_kv_format = 1;
            SavedConversation conv_q8;
            Qwen4MhspHydrationMeta meta_q8;
            const auto q8_st = mongrelkv_mhsp_to_saved_conversation(
                wire.data(), wire.size(), geom, q8_opts, 0, pol, salt, conv_q8, meta_q8, err);
            if ((geom.qsa_head_dim % 64u) == 0u) {
                T_CHECK_MSG(q8_st == MongrelKvStatus::Ok, err);
                T_CHECK(conv_q8.kv[0].format == 1);
                T_CHECK(conv_q8.kv[0].k_scale.size() ==
                        static_cast<size_t>(expected_cells) * geom.qsa_kv_heads * (geom.qsa_head_dim / 64u) * 2u);
            } else {
                T_CHECK(q8_st == MongrelKvStatus::UnsupportedArchitecture);
            }
        }

        // Round-trip SavedConversation -> MHSP v1 (FP32) & MHSP v2 (Int8Group32) -> SavedConversation
        // WITH strict verify_prefix_token_sha256 = true (default)!
        std::vector<uint8_t> rt_v1, rt_v2;
        T_CHECK_MSG(mongrelkv_saved_conversation_to_mhsp(
                        conv, geom, opts, orig_kv_type, /*rquant=FP32*/ 0, mfp, tfp, afp,
                        meta.last_h_nextn, rt_v1, err) == MongrelKvStatus::Ok, err);
        T_CHECK_MSG(mongrelkv_saved_conversation_to_mhsp(
                        conv, geom, opts, orig_kv_type, /*rquant=Int8G32*/ 1, mfp, tfp, afp,
                        meta.last_h_nextn, rt_v2, err) == MongrelKvStatus::Ok, err);
        T_CHECK(rt_v2.size() < rt_v1.size()); // v2 recurrent quantization compresses state!

        Qwen4MhspOptions strict_opts = opts;
        strict_opts.verify_prefix_token_sha256 = true;
        SavedConversation conv_rt;
        Qwen4MhspHydrationMeta meta_rt;
        T_CHECK_MSG(mongrelkv_mhsp_to_saved_conversation(
                        rt_v1.data(), rt_v1.size(), geom, strict_opts, 0, pol, salt, conv_rt, meta_rt, err) == MongrelKvStatus::Ok,
                    err);
        // Tampering prefix_token_sha256 byte in rt_v1 MUST fail closed with SecurityViolation!
        std::vector<uint8_t> tampered_v1 = rt_v1;
        tampered_v1[120] ^= 0xFFu;
        T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                    tampered_v1.data(), tampered_v1.size(), geom, strict_opts, 0, pol, salt, conv_rt, meta_rt, err) ==
                MongrelKvStatus::SecurityViolation);
        // Bit-exact GDN & PLE round-trip through FP32 MHSP v1, preserving (ple_conv_k, ple_ngram, hc)!
        T_CHECK(meta_rt.ple_conv_k == orig_ple_conv_k);
        T_CHECK(meta_rt.ple_ngram == orig_ple_ngram);
        T_CHECK(meta_rt.hc == orig_hc);
        T_CHECK(conv_rt.live.ids == conv.live.ids);
        T_CHECK(conv_rt.live.gdn == conv.live.gdn);
        T_CHECK(conv_rt.live.ple == conv.live.ple);

        // Full Strata RAM ConversationCache, SSD ConversationSpill, and .session file isolation!
        ConversationCache ram_cache(64u << 20, 4);
        SavedConversation std_conv;
        std_conv.live.ids = conv.live.ids;
        std_conv.live.gdn.assign(64, 0x55);
        std_conv.cvec = true;
        T_CHECK(!std_conv.mongrel_kv_isolated);

        // Isolated conversation MUST be refused by ConversationCache::put() and put_exchanged()!
        SavedConversation iso_copy;
        iso_copy.live.ids = conv.live.ids;
        iso_copy.live.gdn = conv.live.gdn;
        iso_copy.cvec = true;
        iso_copy.mongrel_kv_isolated = true;
        iso_copy.cache_isolation_tag = conv.cache_isolation_tag;
        T_CHECK(!ram_cache.put(std::move(iso_copy)));
        T_CHECK(ram_cache.size() == 0);

        // Distinct cache_salt partitions MUST NOT cross-restore in RAM ConversationCache or spill to SSD!
        {
            ConversationCache salted_cache(64u << 20, 4);
            SavedConversation salt_a = std_conv;
            salt_a.cache_salt = "tenant-a";
            T_CHECK(salted_cache.put(std::move(salt_a)));
            std::vector<int32_t> follow_prompt = conv.live.ids;
            follow_prompt.push_back(99);
#ifdef STRATA_WITH_LOOP
            T_CHECK(salted_cache.best(follow_prompt, {}, true, 0, "tenant-a").tokens == (int64_t) conv.live.ids.size());
            T_CHECK(salted_cache.best(follow_prompt, {}, true, 0, "tenant-b").tokens == 0);
            T_CHECK(salted_cache.best(follow_prompt, {}, true, 0, "").tokens == 0);
            T_CHECK(salted_cache.holds(conv.live.ids, {}, true, 0, "tenant-a"));
            T_CHECK(!salted_cache.holds(conv.live.ids, {}, true, 0, "tenant-b"));
#else
            T_CHECK(salted_cache.best(follow_prompt, {}, true, "tenant-a").tokens == (int64_t) conv.live.ids.size());
            T_CHECK(salted_cache.best(follow_prompt, {}, true, "tenant-b").tokens == 0);
            T_CHECK(salted_cache.best(follow_prompt, {}, true, "").tokens == 0);
            T_CHECK(salted_cache.holds(conv.live.ids, {}, true, "tenant-a"));
            T_CHECK(!salted_cache.holds(conv.live.ids, {}, true, "tenant-b"));
#endif
        }

        // Isolated & salted conversations MUST be refused by ConversationSpill::put() (SSD tier) and session_file_write()!
        DirGuard dg{make_temp_dir("spill")};
        T_CHECK(!dg.dir.empty());
        ConversationSpill ssd;
        const SessionFileIdentity sid{0x1234ull, 0x5678ull};
        T_CHECK(ssd.open(dg.dir / "spill", 128u << 20, err));
        T_CHECK(!ssd.put(conv, sid, err));
        SavedConversation salt_spill = std_conv;
        salt_spill.cache_salt = "tenant-a";
        T_CHECK(!ssd.put(salt_spill, sid, err));
        T_CHECK(ssd.size() == 0);

        size_t written_b = 0;
        SessionStatus sst;
        T_CHECK(!session_file_write((dg.dir / "blocked.session").string(), conv, sid, written_b, err, {}, &sst));
        T_CHECK(sst.error == SessionError::invalid);
        T_CHECK(!fs::exists(dg.dir / "blocked.session"));

        // [P1-1] Single-fingerprint policy (model_fingerprint alone, tokenizer_fingerprint alone, or adapter alone)
        // MUST pass on exact match and reject on mismatch (never fail because another optional fp is unset)!
        {
            char m_hex[65], t_hex[65], a_hex[65];
            mk_hex_encode(mfp, MK_SHA256_BYTES, m_hex);
            mk_hex_encode(tfp, MK_SHA256_BYTES, t_hex);
            mk_hex_encode(afp, MK_SHA256_BYTES, a_hex);

            MongrelKvPolicy model_only;
            model_only.expected_model_fingerprint = m_hex;
            SavedConversation c_fp;
            Qwen4MhspHydrationMeta m_fp;
            T_CHECK_MSG(mongrelkv_mhsp_to_saved_conversation(
                            wire.data(), wire.size(), geom, opts, 0, model_only, salt, c_fp, m_fp, err) ==
                            MongrelKvStatus::Ok,
                        err);

            MongrelKvPolicy tok_only;
            tok_only.expected_tokenizer_fingerprint = t_hex;
            T_CHECK_MSG(mongrelkv_mhsp_to_saved_conversation(
                            wire.data(), wire.size(), geom, opts, 0, tok_only, salt, c_fp, m_fp, err) ==
                            MongrelKvStatus::Ok,
                        err);

            MongrelKvPolicy adp_only;
            adp_only.expected_adapter_fingerprint = a_hex;
            T_CHECK_MSG(mongrelkv_mhsp_to_saved_conversation(
                            wire.data(), wire.size(), geom, opts, 0, adp_only, salt, c_fp, m_fp, err) ==
                            MongrelKvStatus::Ok,
                        err);

            MongrelKvPolicy bad_model;
            bad_model.expected_model_fingerprint = std::string(64, '0');
            if (bad_model.expected_model_fingerprint == m_hex) bad_model.expected_model_fingerprint[0] = '1';
            T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                        wire.data(), wire.size(), geom, opts, 0, bad_model, salt, c_fp, m_fp, err) ==
                    MongrelKvStatus::SecurityViolation);

            // Same single-fingerprint check on CHSP: exact model_fingerprint match returns UnsupportedArchitecture,
            // while mismatch returns SecurityViolation.
            const auto chsp_bytes = read_raw_file(conf / "positive" / "chsp_v1.chsp");
            mk_chsp_page_t cp{};
            T_CHECK(mk_chsp_decode(chsp_bytes.data(), chsp_bytes.size(), &cp) == MK_OK);
            char cm_hex[65];
            mk_hex_encode(cp.envelope.model_fingerprint, MK_SHA256_BYTES, cm_hex);
            mk_chsp_page_free(&cp);
            MongrelKvPolicy chsp_model_only;
            chsp_model_only.expected_model_fingerprint = cm_hex;
            T_CHECK(mongrelkv_validate_chsp_fail_closed(chsp_bytes.data(), chsp_bytes.size(), chsp_model_only, err) ==
                    MongrelKvStatus::UnsupportedArchitecture);
            MongrelKvPolicy chsp_bad_model;
            chsp_bad_model.expected_model_fingerprint = std::string(64, 'f');
            if (chsp_bad_model.expected_model_fingerprint == cm_hex) chsp_bad_model.expected_model_fingerprint[0] = '0';
            T_CHECK(mongrelkv_validate_chsp_fail_closed(chsp_bytes.data(), chsp_bytes.size(), chsp_bad_model, err) ==
                    MongrelKvStatus::SecurityViolation);
        }

        // Standard (non-MongrelKV) conversation still parks & matches cleanly with zero regression!
        T_CHECK(ram_cache.put(std::move(std_conv)));
        T_CHECK(ram_cache.size() == 1);
        std::vector<int32_t> query_ids = conv.live.ids;
        query_ids.push_back(42);
        const auto m = ram_cache.best(query_ids, {}, true);
        T_CHECK(m.tokens == static_cast<int64_t>(conv.live.ids.size()));
    }
    ++g_passed;
}

void test_pr_review_security_regressions(const fs::path& conf) {
    const fs::path tmp = make_temp_dir("strata_mk_pr_review");
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } clean{tmp};

    // 1. mongrelkv_read_hmac_key_file enforces O_NOFOLLOW, S_ISREG, 0600, and 4096 B ceiling.
    const fs::path key_ok = tmp / "hmac_ok.key";
    write_raw_file(key_ok, "secret\n", 7u);
    ::chmod(key_ok.c_str(), 0600);
    std::string out_key, err;
    T_CHECK_MSG(mongrelkv_read_hmac_key_file(key_ok.string(), out_key, err) == MongrelKvStatus::Ok, err);
    T_CHECK(out_key == "secret");

    const fs::path key_644 = tmp / "hmac_644.key";
    write_raw_file(key_644, "secret", 6u);
    ::chmod(key_644.c_str(), 0644);
    T_CHECK(mongrelkv_read_hmac_key_file(key_644.string(), out_key, err) == MongrelKvStatus::SecurityViolation);

    const fs::path key_sym = tmp / "hmac_sym.key";
    fs::create_symlink(key_ok, key_sym);
    T_CHECK(mongrelkv_read_hmac_key_file(key_sym.string(), out_key, err) == MongrelKvStatus::SecurityViolation);

    const fs::path key_fifo = tmp / "hmac_fifo.key";
    T_CHECK(::mkfifo(key_fifo.c_str(), 0600) == 0);
    T_CHECK(mongrelkv_read_hmac_key_file(key_fifo.string(), out_key, err) == MongrelKvStatus::SecurityViolation);

    // 2. Hybrid MHSP envelope<->manifest cross-check in mongrelkv_load_and_verify.
    const fs::path allow = tmp / "allow";
    fs::create_directories(allow);
    const auto mhsp = read_raw_file(conf / "positive" / "mhsp_v1.mhsp");
    mk_mhsp_page_t mp{};
    T_CHECK(mk_mhsp_decode(mhsp.data(), mhsp.size(), &mp) == MK_OK);
    char m_hex[65], t_hex[65], a_hex[65], p_hex[65];
    mk_hex_encode(mp.envelope.model_fingerprint, MK_SHA256_BYTES, m_hex);
    mk_hex_encode(mp.envelope.tokenizer_fingerprint, MK_SHA256_BYTES, t_hex);
    mk_hex_encode(mp.envelope.adapter_fingerprint, MK_SHA256_BYTES, a_hex);
    mk_hex_encode(mp.envelope.prefix_token_sha256, MK_SHA256_BYTES, p_hex);
    const uint32_t n_pos = mp.envelope.n_pos;
    const uint32_t tmax = mp.envelope.tmax;
    mk_mhsp_page_free(&mp);

    const std::string raw_txt = "mhsp hybrid provenance raw bytes";
    uint8_t raw_sha[MK_SHA256_BYTES], comb_sha[MK_SHA256_BYTES];
    mk_sha256(reinterpret_cast<const uint8_t*>(raw_txt.data()), raw_txt.size(), raw_sha);
    mk_combined_page_checksum(reinterpret_cast<const uint8_t*>(raw_txt.data()), raw_txt.size(),
                              mhsp.data(), mhsp.size(), comb_sha);
    char raw_hex[65], comb_hex[65];
    mk_hex_encode(raw_sha, MK_SHA256_BYTES, raw_hex);
    mk_hex_encode(comb_sha, MK_SHA256_BYTES, comb_hex);

    auto write_hybrid_case = [&](const std::string& stem, uint32_t mf_npos, const char* fam,
                                 const char* mf_model, int mf_origin) {
        write_raw_file(allow / (stem + ".mhsp"), mhsp.data(), mhsp.size());
        write_raw_file(allow / (stem + ".raw"), raw_txt.data(), raw_txt.size());
        const std::string mf =
            std::string("{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,") +
            "\"principal_scope\":[1,1],\"policy_generation\":1,\"transaction_generation\":1," +
            "\"valid_from_ts\":0,\"valid_to_ts\":0," +
            "\"content_hash\":\"" + raw_hex + "\"," +
            "\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"" + t_hex + "\"," +
            "\"token_ids\":[],\"byte_token_map\":[],\"embedder_fingerprint\":\"\"," +
            "\"representation_kind\":\"qwen4_hybrid_state\"," +
            "\"model_fingerprint\":\"" + mf_model + "\"," +
            "\"adapter_fingerprint\":\"" + a_hex + "\"," +
            "\"layer_set\":[],\"shape\":[],\"dtype\":\"fp32\",\"quantization\":\"none\"," +
            "\"position_contract\":\"prefix_only\",\"payload_reference\":\"" + stem + ".mhsp\"," +
            "\"checksum\":\"" + comb_hex + "\"," +
            "\"manifest_schema\":1,\"prefix_token_sha256\":\"" + p_hex + "\"," +
            "\"n_pos\":" + std::to_string(mf_npos) +
            ",\"tmax\":" + std::to_string(tmax) +
            ",\"enable_thinking\":false,\"family\":\"" + fam + "\"" +
            (mf_origin != 0 ? ",\"captured_token_origin\":" + std::to_string(mf_origin) : "") +
            "}";
        write_raw_file(allow / (stem + ".manifest.json"), mf.data(), mf.size());
    };

    MongrelKvPolicy pol;
    pol.allowed_dirs = {allow.string()};
    MongrelKvLoadRequest req;
    MongrelKvLoadedPage loaded;

    write_hybrid_case("good_h", n_pos, "qwen4", m_hex, 0);
    req.page_path = "good_h.mhsp";
    T_CHECK_MSG(mongrelkv_load_and_verify(pol, req, loaded, err) == MongrelKvStatus::Ok, err);

    write_hybrid_case("bad_npos", n_pos + 17u, "qwen4", m_hex, 0);
    req.page_path = "bad_npos.mhsp";
    T_CHECK(mongrelkv_load_and_verify(pol, req, loaded, err) == MongrelKvStatus::SecurityViolation);

    write_hybrid_case("bad_fam", n_pos, "cascade", m_hex, 0);
    req.page_path = "bad_fam.mhsp";
    T_CHECK(mongrelkv_load_and_verify(pol, req, loaded, err) == MongrelKvStatus::SecurityViolation);

    std::string wrong_m = m_hex;
    wrong_m[0] = (wrong_m[0] == 'a') ? 'b' : 'a';
    write_hybrid_case("bad_fp", n_pos, "qwen4", wrong_m.c_str(), 0);
    req.page_path = "bad_fp.mhsp";
    T_CHECK(mongrelkv_load_and_verify(pol, req, loaded, err) == MongrelKvStatus::SecurityViolation);

    write_hybrid_case("bad_origin", n_pos, "qwen4", m_hex, 8);
    req.page_path = "bad_origin.mhsp";
    T_CHECK(mongrelkv_load_and_verify(pol, req, loaded, err) == MongrelKvStatus::SecurityViolation);
    ++g_passed;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string conf_s = resolve_conformance_dir(argc, argv);
    if (conf_s.empty()) {
        std::fprintf(stderr, "SKIP: MongrelKV conformance directory not found (pass --conformance or MONGRELKV_CONFORMANCE_DIR)\n");
        return 77;
    }
    const fs::path conf(conf_s);
    std::printf("Running Strata MongrelKV tests (conformance=%s)...\n", conf_s.c_str());

    test_conformance_positive(conf);
    test_conformance_negative(conf);
    test_conformance_rope(conf);
    test_security_and_filesystem(conf);
    test_sparse_mkkv_empty_swa_and_glimmer_isolation(conf);
    test_mhsp_saved_conversation_and_strata_cache_isolation(conf);
    test_pr_review_security_regressions(conf);

    std::printf("Strata MongrelKV tests: %s (%d groups passed, %d failed)\n",
                g_failed == 0 ? "PASS" : "FAIL", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
