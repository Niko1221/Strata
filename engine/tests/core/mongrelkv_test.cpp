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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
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
                const bool has_v = page.layers[li].v_data_len != 0;
                std::vector<float> kf(ne), vf(has_v ? ne : 0);
                T_CHECK_MSG(mk_mkkv_dequantize_layer(&page, li, kf.data(), has_v ? vf.data() : nullptr, ne) == MK_OK, rel_file);
                mk_sha256_update(&hctx, reinterpret_cast<const uint8_t*>(kf.data()), ne * sizeof(float));
                if (has_v) {
                    mk_sha256_update(&hctx, reinterpret_cast<const uint8_t*>(vf.data()), ne * sizeof(float));
                }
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
    T_CHECK(count >= 11);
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

// ---- Group 8: Fast CRC32 & SHA-256 bit-exact parity vs upstream mk_crc32 / mk_sha256 ----

void test_fast_crc32_and_sha256_parity() {
    // IEEE 802.3 standard check value for "123456789" MUST be 0xCBF43926 (NOT Castagnoli 0xE3069283!).
    {
        const uint8_t check[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
        T_CHECK(mongrelkv_crc32(nullptr, 0) == 0u);
        T_CHECK(mongrelkv_crc32(check, 0) == 0u);
        T_CHECK(mongrelkv_crc32(check, 9) == 0xCBF43926u);
        T_CHECK(mongrelkv_crc32(check, 9) == mk_crc32(check, 9));
    }

    // CRC32 parity across every length 0..513 + unaligned offsets 0..31.
    std::vector<uint8_t> pattern(2048);
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint8_t>((i * 173u + 37u) ^ (i >> 3));
    }
    for (size_t len = 0; len <= 513; ++len) {
        const uint32_t fast = mongrelkv_crc32(pattern.data(), len);
        const uint32_t ref = mk_crc32(pattern.data(), len);
        T_CHECK_MSG(fast == ref, "CRC32 mismatch at len=" + std::to_string(len));
    }
    for (size_t off = 0; off < 32; ++off) {
        for (size_t len : {size_t{0}, size_t{1}, size_t{7}, size_t{15}, size_t{16}, size_t{63},
                           size_t{64}, size_t{65}, size_t{127}, size_t{128}, size_t{129},
                           size_t{257}, size_t{1025}}) {
            const uint32_t fast = mongrelkv_crc32(pattern.data() + off, len);
            const uint32_t ref = mk_crc32(pattern.data() + off, len);
            T_CHECK_MSG(fast == ref, "unaligned CRC32 mismatch off=" + std::to_string(off) +
                                     " len=" + std::to_string(len));
        }
    }
    // Incremental CRC32 update across awkward chunk splits.
    {
        uint32_t inc = 0u;
        size_t pos = 0u;
        const size_t chunks[] = {1, 3, 7, 15, 64, 13, 128, 63, 1, 257, 99, 512};
        for (size_t ch : chunks) {
            inc = mongrelkv_crc32_update(inc, pattern.data() + pos, ch);
            pos += ch;
        }
        T_CHECK(inc == mongrelkv_crc32(pattern.data(), pos));
        T_CHECK(inc == mk_crc32(pattern.data(), pos));
    }

    // SHA-256 NIST FIPS 180-4 golden vectors ("", "abc") + critical boundary lengths.
    {
        uint8_t d_empty[32]{}, d_abc[32]{};
        char hex[65];
        mongrelkv_sha256(nullptr, 0, d_empty);
        mk_hex_encode(d_empty, 32, hex);
        T_CHECK(std::string(hex) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

        const uint8_t abc[3] = {'a', 'b', 'c'};
        mongrelkv_sha256(abc, 3, d_abc);
        mk_hex_encode(d_abc, 32, hex);
        T_CHECK(std::string(hex) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
    for (size_t len : {size_t{0}, size_t{1}, size_t{54}, size_t{55}, size_t{56}, size_t{57},
                       size_t{63}, size_t{64}, size_t{65}, size_t{119}, size_t{120}, size_t{127},
                       size_t{128}, size_t{129}, size_t{191}, size_t{192}, size_t{257}, size_t{1025}}) {
        for (size_t off : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{15}}) {
            uint8_t fast_d[32]{}, ref_d[32]{};
            mongrelkv_sha256(pattern.data() + off, len, fast_d);
            mk_sha256(pattern.data() + off, len, ref_d);
            T_CHECK_MSG(std::memcmp(fast_d, ref_d, 32) == 0,
                        "SHA-256 mismatch off=" + std::to_string(off) + " len=" + std::to_string(len));
        }
    }
    // Incremental MongrelKvSha256::update + reset() reuse parity.
    {
        MongrelKvSha256 ctx;
        size_t pos = 0u;
        const size_t chunks[] = {1, 55, 1, 7, 64, 63, 1, 128, 5, 513};
        for (size_t ch : chunks) {
            ctx.update(pattern.data() + pos, ch);
            pos += ch;
        }
        uint8_t inc_d[32]{}, ref_d[32]{};
        ctx.final(inc_d);
        mk_sha256(pattern.data(), pos, ref_d);
        T_CHECK(std::memcmp(inc_d, ref_d, 32) == 0);

        ctx.reset();
        ctx.update(pattern.data() + 5, 193);
        ctx.final(inc_d);
        mk_sha256(pattern.data() + 5, 193, ref_d);
        T_CHECK(std::memcmp(inc_d, ref_d, 32) == 0);
    }

    // Multi-MiB (4 MiB + 17 bytes) unaligned parity for both CRC32 and SHA-256.
    {
        const size_t n_big = 4u * 1024u * 1024u + 20u;
        std::vector<uint8_t> big(n_big);
        for (size_t i = 0; i < n_big; ++i) {
            big[i] = static_cast<uint8_t>((i * 251u + 13u) ^ ((i >> 7) * 7u));
        }
        const uint8_t* ptr = big.data() + 3;
        const size_t len = n_big - 3u;
        T_CHECK(mongrelkv_crc32(ptr, len) == mk_crc32(ptr, len));

        uint8_t fast_d[32]{}, ref_d[32]{}, inc_d[32]{};
        mongrelkv_sha256(ptr, len, fast_d);
        mk_sha256(ptr, len, ref_d);
        T_CHECK(std::memcmp(fast_d, ref_d, 32) == 0);

        MongrelKvSha256 ctx;
        ctx.update(ptr, 12345u);
        ctx.update(ptr + 12345u, len - 12345u);
        ctx.final(inc_d);
        T_CHECK(std::memcmp(inc_d, ref_d, 32) == 0);
    }
    ++g_passed;
}

// ---- Group 9: MHSP fused KV packing (F16/Q8_0 -> FP16/INT8-g64), parallel GDN/PLE transpose parity & negatives ----

void test_mhsp_pack_and_transpose_parity_and_negatives(const fs::path& conf) {
    auto f16_to_f32_ref = [](uint16_t h) -> float {
        const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t frac = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0) {
            if (frac == 0) bits = sign;
            else {
                uint32_t f = frac;
                int e = -14;
                while ((f & 0x0400u) == 0) { f <<= 1; --e; }
                f &= 0x03FFu;
                bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
            }
        } else if (exp == 0x1Fu) {
            bits = sign | 0x7F800000u | (frac << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };
    auto f32_to_f16_ref = [](float x) -> uint16_t {
        uint16_t out = 0;
        if (mk_f32_to_f16_finite(x, &out) != MK_OK) return 0x7C00u;
        return out;
    };

    auto run_case = [&](uint32_t n_gdn, uint32_t n_qsa, uint32_t n_pos, uint32_t conv_hist,
                        bool row_head_col, bool pairing_tiled, bool with_mtp,
                        uint8_t src_kv_type, int target_kv_fmt) {
        strata::bridge::HybridGeometry geom{};
        geom.n_layers = n_gdn + n_qsa;
        geom.n_gdn = n_gdn;
        geom.n_qsa = n_qsa;
        geom.qsa_interval = n_qsa > 0 ? (geom.n_layers / n_qsa) : 4u;
        geom.gdn_hk = 2;
        geom.gdn_hv = 4;
        geom.gdn_dk = 64;
        geom.gdn_dv = 64;
        geom.conv_channels = 2u * geom.gdn_hk * geom.gdn_dk + geom.gdn_hv * geom.gdn_dv; // 512
        geom.conv_hist = conv_hist;
        geom.qsa_kv_heads = 2;
        geom.qsa_head_dim = 128;
        geom.idx_dim = 32;
        geom.idx_block = 4;
        geom.d_embed = 256;
        geom.ple_hist = 9;
        geom.vocab = 32000;

        const uint32_t hc = 4u;
        const uint32_t vpk = geom.gdn_hv / geom.gdn_hk;
        const int64_t ps = 4;
        const int64_t cells = ((static_cast<int64_t>(n_pos) + ps - 1) / ps) * ps;

        // Build canonical MHSP page directly so we know exact source tensors for bit-exact reference verification.
        std::vector<int32_t> tok_hist(n_pos);
        std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u);
        for (uint32_t i = 0; i < n_pos; ++i) {
            tok_hist[i] = static_cast<int32_t>((i * 97u + 11u) % geom.vocab);
            const uint32_t u = static_cast<uint32_t>(tok_hist[i]);
            tok_le[i * 4 + 0] = static_cast<uint8_t>(u & 0xFFu);
            tok_le[i * 4 + 1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
            tok_le[i * 4 + 2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
            tok_le[i * 4 + 3] = static_cast<uint8_t>((u >> 24) & 0xFFu);
        }

        const size_t gdn_state_elems = static_cast<size_t>(geom.gdn_hv) * geom.gdn_dk * geom.gdn_dv;
        const size_t gdn_conv_elems = static_cast<size_t>(geom.conv_channels) * geom.conv_hist;
        const size_t kv_elems = static_cast<size_t>(n_pos) * geom.qsa_kv_heads * geom.qsa_head_dim;
        const size_t kv_bytes = (src_kv_type == MK_HYBRID_KV_F16) ? (kv_elems * 2u) : ((kv_elems / 32u) * 34u);

        std::vector<std::vector<float>> gdn_s_src(n_gdn), gdn_c_src(n_gdn);
        const size_t total_kv_layers = n_qsa + (with_mtp ? 1u : 0u);
        std::vector<std::vector<uint8_t>> k_src_all(total_kv_layers), v_src_all(total_kv_layers);
        std::vector<std::vector<float>> ring_src(n_qsa), pool_src(n_qsa);
        const uint32_t n_complete = n_pos / geom.idx_block;

        for (uint32_t gi = 0; gi < n_gdn; ++gi) {
            gdn_s_src[gi].resize(gdn_state_elems);
            for (size_t i = 0; i < gdn_state_elems; ++i) {
                gdn_s_src[gi][i] = static_cast<float>(static_cast<int>((i + gi * 31u) % 211u) - 105) * 0.025f;
            }
            gdn_c_src[gi].resize(gdn_conv_elems);
            for (size_t i = 0; i < gdn_conv_elems; ++i) {
                gdn_c_src[gi][i] = static_cast<float>(static_cast<int>((i + gi * 17u) % 199u) - 99) * 0.05f;
            }
        }
        for (size_t qi = 0; qi < total_kv_layers; ++qi) {
            k_src_all[qi].resize(kv_bytes);
            v_src_all[qi].resize(kv_bytes);
            if (src_kv_type == MK_HYBRID_KV_F16) {
                for (size_t i = 0; i < kv_elems; ++i) {
                    const uint16_t hk = static_cast<uint16_t>((((i + qi) & 1u) << 15) | ((11u + ((i + qi) % 6u)) << 10) |
                                                              ((i * 41u + qi * 13u) & 0x3FFu));
                    const uint16_t hv = static_cast<uint16_t>((((i + qi + 1u) & 1u) << 15) | ((11u + ((i + qi + 2u) % 6u)) << 10) |
                                                              ((i * 53u + qi * 7u) & 0x3FFu));
                    k_src_all[qi][i * 2u + 0u] = static_cast<uint8_t>(hk & 0xFFu);
                    k_src_all[qi][i * 2u + 1u] = static_cast<uint8_t>(hk >> 8);
                    v_src_all[qi][i * 2u + 0u] = static_cast<uint8_t>(hv & 0xFFu);
                    v_src_all[qi][i * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
                }
            } else {
                const size_t n_blocks = kv_elems / 32u;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const uint16_t sk = static_cast<uint16_t>((10u + ((b + qi) % 5u)) << 10 | ((b * 19u) & 0x3FFu));
                    const uint16_t sv = static_cast<uint16_t>((10u + ((b + qi + 1u) % 5u)) << 10 | ((b * 23u) & 0x3FFu));
                    k_src_all[qi][b * 34u + 0u] = static_cast<uint8_t>(sk & 0xFFu);
                    k_src_all[qi][b * 34u + 1u] = static_cast<uint8_t>(sk >> 8);
                    v_src_all[qi][b * 34u + 0u] = static_cast<uint8_t>(sv & 0xFFu);
                    v_src_all[qi][b * 34u + 1u] = static_cast<uint8_t>(sv >> 8);
                    for (size_t j = 0; j < 32u; ++j) {
                        const int8_t qk = static_cast<int8_t>(static_cast<int>((b * 7u + j * 11u + qi) % 253u) - 126);
                        const int8_t qv = static_cast<int8_t>(static_cast<int>((b * 13u + j * 5u + qi) % 253u) - 126);
                        k_src_all[qi][b * 34u + 2u + j] = static_cast<uint8_t>(qk);
                        v_src_all[qi][b * 34u + 2u + j] = static_cast<uint8_t>(qv);
                    }
                }
            }
            if (qi < n_qsa) {
                ring_src[qi].resize(64u * geom.idx_dim);
                for (size_t i = 0; i < ring_src[qi].size(); ++i) ring_src[qi][i] = static_cast<float>((i + qi) % 37u) * 0.1f;
                pool_src[qi].resize(static_cast<size_t>(n_complete) * geom.idx_dim);
                for (size_t i = 0; i < pool_src[qi].size(); ++i) pool_src[qi][i] = static_cast<float>((i + qi) % 53u) * 0.05f;
            }
        }

        const uint32_t hc_dim = hc * geom.d_embed;
        std::vector<float> ple_src(static_cast<size_t>(geom.ple_hist) * hc_dim);
        for (size_t i = 0; i < ple_src.size(); ++i) {
            ple_src[i] = static_cast<float>(static_cast<int>(i % 227u) - 113) * 0.01f;
        }
        std::vector<float> last_h(hc_dim, 0.25f);

        mk_mhsp_page_t mp{};
        mp.envelope.version = MK_HYBRID_VERSION_V1;
        mp.envelope.n_pos = n_pos;
        mp.envelope.tmax = n_pos;
        std::memset(mp.envelope.model_fingerprint, 0x41, 32);
        std::memset(mp.envelope.tokenizer_fingerprint, 0x42, 32);
        std::memset(mp.envelope.adapter_fingerprint, 0x43, 32);
        mongrelkv_sha256(tok_le.data(), tok_le.size(), mp.envelope.prefix_token_sha256);

        mp.header.hidden = geom.d_embed;
        mp.header.n_layers = geom.n_layers;
        mp.header.n_qsa = geom.n_qsa;
        mp.header.n_gdn = geom.n_gdn;
        mp.header.n_kv_heads = geom.qsa_kv_heads;
        mp.header.head_dim = geom.qsa_head_dim;
        mp.header.idx_hd = geom.idx_dim;
        mp.header.idx_kpool = geom.idx_block;
        mp.header.ple_index = 1u;
        mp.header.hc = hc;
        mp.header.gdn_nk = geom.gdn_hk;
        mp.header.gdn_nv = geom.gdn_hv;
        mp.header.gdn_dk = geom.gdn_dk;
        mp.header.gdn_dv = geom.gdn_dv;
        mp.header.gdn_dconv = geom.conv_hist + 1u;
        mp.header.ple_conv_k = 4u;
        mp.header.ple_ngram = 3u;
        mp.header.vocab = geom.vocab;
        mp.header.kv_type = src_kv_type;
        mp.header.has_mtp = with_mtp ? 1u : 0u;

        std::vector<mk_mhsp_layer_t> rows;
        uint32_t gi = 0, qi = 0;
        for (uint32_t l = 0; l < geom.n_layers; ++l) {
            mk_mhsp_layer_t lr{};
            lr.row.layer_id = static_cast<uint16_t>(l);
            const bool is_qsa = ((l + 1u) % geom.qsa_interval == 0u) && (qi < n_qsa);
            if (!is_qsa && gi < n_gdn) {
                lr.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
                lr.row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
                lr.row.pool_stride = 1u;
                lr.row.n_pool = n_pos;
                lr.gdn_state = gdn_s_src[gi].data();
                lr.gdn_state_len = gdn_s_src[gi].size();
                lr.gdn_conv_state = gdn_c_src[gi].data();
                lr.gdn_conv_len = gdn_c_src[gi].size();
                ++gi;
            } else {
                lr.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
                lr.row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
                lr.row.pool_stride = geom.idx_block;
                lr.row.n_pool = n_complete;
                lr.k_bytes = k_src_all[qi].data();
                lr.v_bytes = v_src_all[qi].data();
                lr.kv_bytes_len = kv_bytes;
                lr.indexer_ring = ring_src[qi].data();
                lr.indexer_ring_len = ring_src[qi].size();
                lr.indexer_pooled_keys = pool_src[qi].empty() ? nullptr : pool_src[qi].data();
                lr.indexer_pooled_len = pool_src[qi].size();
                ++qi;
            }
            rows.push_back(lr);
        }
        if (with_mtp) {
            mk_mhsp_layer_t lr{};
            lr.row.layer_id = static_cast<uint16_t>(geom.n_layers);
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_MTP;
            lr.row.presence = MK_MHSP_PRESENCE_KV;
            lr.row.pool_stride = 1u;
            lr.row.n_pool = n_pos;
            lr.k_bytes = k_src_all[n_qsa].data();
            lr.v_bytes = v_src_all[n_qsa].data();
            lr.kv_bytes_len = kv_bytes;
            rows.push_back(lr);
        }

        mp.layers = rows.data();
        mp.n_layer_rows = rows.size();
        mp.ple_conv = ple_src.data();
        mp.ple_conv_len = ple_src.size();
        mp.tok_hist = tok_hist.data();
        mp.tok_hist_len = tok_hist.size();
        mp.last_h_nextn = last_h.data();
        mp.last_h_nextn_len = last_h.size();

        uint8_t* wire = nullptr;
        size_t wire_len = 0;
        T_CHECK(mk_mhsp_encode(&mp, MK_RECURRENT_FP32, &wire, &wire_len) == MK_OK);
        struct WireGuard { uint8_t* p; ~WireGuard() { mk_free(p); } } wg{wire};

        MongrelKvPolicy pol;
        Qwen4MhspOptions opts;
        opts.gdn_state_row_head_col = row_head_col;
        opts.gdn_pairing_tiled = pairing_tiled;
        opts.ple_hc_dim = hc_dim;
        opts.ple_conv_k = 4u;
        opts.ple_ngram = 3u;
        opts.has_mtp = with_mtp;
        opts.kv_page_size = ps;
        opts.target_kv_format = target_kv_fmt;

        SavedConversation conv;
        Qwen4MhspHydrationMeta meta;
        std::string err;
        T_CHECK_MSG(mongrelkv_mhsp_to_saved_conversation(
                        wire, wire_len, geom, opts, 0, pol, "mongrelkv:parity", conv, meta, err) == MongrelKvStatus::Ok,
                    err);
        T_CHECK(conv.kv.size() == total_kv_layers);

        // 1. Bit-exact GDN state & conv transpose verification against independent scalar reference!
        const size_t gdn_layer_floats = gdn_state_elems + gdn_conv_elems;
        std::vector<float> got_gdn(n_gdn * gdn_layer_floats);
        T_CHECK(conv.live.gdn.size() == got_gdn.size() * sizeof(float));
        std::memcpy(got_gdn.data(), conv.live.gdn.data(), conv.live.gdn.size());
        const uint32_t qk_ch = 2u * geom.gdn_hk * geom.gdn_dk;
        for (uint32_t l = 0; l < n_gdn; ++l) {
            const float* gs = got_gdn.data() + static_cast<size_t>(l) * gdn_layer_floats;
            const float* gc = gs + gdn_state_elems;
            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t src_vh = qh * vpk + v;
                    const uint32_t dst_vh = pairing_tiled ? (v * geom.gdn_hk + qh) : (qh * vpk + v);
                    for (uint32_t dk = 0; dk < geom.gdn_dk; ++dk) {
                        for (uint32_t dv = 0; dv < geom.gdn_dv; ++dv) {
                            const float exp_v = gdn_s_src[l][(static_cast<size_t>(src_vh) * geom.gdn_dv + dv) * geom.gdn_dk + dk];
                            const size_t didx = row_head_col
                                ? ((static_cast<size_t>(dk) * geom.gdn_hv + dst_vh) * geom.gdn_dv + dv)
                                : ((static_cast<size_t>(dst_vh) * geom.gdn_dk + dk) * geom.gdn_dv + dv);
                            T_CHECK(gs[didx] == exp_v);
                        }
                    }
                }
            }
            for (uint32_t ch = 0; ch < qk_ch; ++ch) {
                for (uint32_t t = 0; t < geom.conv_hist; ++t) {
                    T_CHECK(gc[static_cast<size_t>(ch) * geom.conv_hist + t] ==
                            gdn_c_src[l][static_cast<size_t>(t) * geom.conv_channels + ch]);
                }
            }
            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t src_vh = qh * vpk + v;
                    const uint32_t dst_vh = pairing_tiled ? (v * geom.gdn_hk + qh) : (qh * vpk + v);
                    for (uint32_t dv = 0; dv < geom.gdn_dv; ++dv) {
                        const uint32_t sc = qk_ch + src_vh * geom.gdn_dv + dv;
                        const uint32_t dc = qk_ch + dst_vh * geom.gdn_dv + dv;
                        for (uint32_t t = 0; t < geom.conv_hist; ++t) {
                            T_CHECK(gc[static_cast<size_t>(dc) * geom.conv_hist + t] ==
                                    gdn_c_src[l][static_cast<size_t>(t) * geom.conv_channels + sc]);
                        }
                    }
                }
            }
        }

        // 2. Bit-exact PLE transpose verification!
        std::vector<float> got_ple(ple_src.size());
        T_CHECK(conv.live.ple.size() == got_ple.size() * sizeof(float));
        std::memcpy(got_ple.data(), conv.live.ple.data(), conv.live.ple.size());
        for (uint32_t ch = 0; ch < hc_dim; ++ch) {
            for (uint32_t r = 0; r < geom.ple_hist; ++r) {
                T_CHECK(got_ple[static_cast<size_t>(ch) * geom.ple_hist + r] ==
                        ple_src[static_cast<size_t>(r) * hc_dim + ch]);
            }
        }

        // 3. Bit-exact KV packing verification (including zero-padding in [n_pos, cells))!
        for (size_t li = 0; li < total_kv_layers; ++li) {
            // Reference dequantize source layer K and V to FP32
            std::vector<float> kf(kv_elems), vf(kv_elems);
            T_CHECK(mk_hybrid_kv_dequantize(k_src_all[li].data(), kv_bytes, src_kv_type,
                                            n_pos, geom.qsa_kv_heads, geom.qsa_head_dim, kf.data(), kv_elems) == MK_OK);
            T_CHECK(mk_hybrid_kv_dequantize(v_src_all[li].data(), kv_bytes, src_kv_type,
                                            n_pos, geom.qsa_kv_heads, geom.qsa_head_dim, vf.data(), kv_elems) == MK_OK);

            const uint32_t kh = geom.qsa_kv_heads;
            const uint32_t hd = geom.qsa_head_dim;
            if (target_kv_fmt == 0) {
                std::vector<uint16_t> exp_k(static_cast<size_t>(cells) * kh * hd, 0u);
                std::vector<uint16_t> exp_v(static_cast<size_t>(cells) * kh * hd, 0u);
                for (uint32_t pos = 0; pos < n_pos; ++pos) {
                    const size_t pg = pos / static_cast<size_t>(ps);
                    const size_t off = pos % static_cast<size_t>(ps);
                    for (uint32_t h = 0; h < kh; ++h) {
                        const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                        const size_t sbase = (static_cast<size_t>(pos) * kh + h) * hd;
                        for (uint32_t d = 0; d < hd; ++d) {
                            if (src_kv_type == MK_HYBRID_KV_F16) {
                                const size_t si = (sbase + d) * 2u;
                                exp_k[row * hd + d] = static_cast<uint16_t>(k_src_all[li][si]) |
                                                      (static_cast<uint16_t>(k_src_all[li][si + 1u]) << 8);
                                exp_v[row * hd + d] = static_cast<uint16_t>(v_src_all[li][si]) |
                                                      (static_cast<uint16_t>(v_src_all[li][si + 1u]) << 8);
                            } else {
                                exp_k[row * hd + d] = f32_to_f16_ref(kf[sbase + d]);
                                exp_v[row * hd + d] = f32_to_f16_ref(vf[sbase + d]);
                            }
                        }
                    }
                }
                std::vector<uint8_t> got_k(exp_k.size() * 2u), got_v(exp_v.size() * 2u);
                T_CHECK(conv.kv[li].k.size() == got_k.size() && conv.kv[li].v.size() == got_v.size());
                T_CHECK(conv.kv[li].k.read(got_k.data(), 0, got_k.size()));
                T_CHECK(conv.kv[li].v.read(got_v.data(), 0, got_v.size()));
                T_CHECK(std::memcmp(got_k.data(), exp_k.data(), got_k.size()) == 0);
                T_CHECK(std::memcmp(got_v.data(), exp_v.data(), got_v.size()) == 0);
            } else {
                const uint32_t groups = hd / 64u;
                std::vector<int8_t> exp_kq(static_cast<size_t>(cells) * kh * hd, 0);
                std::vector<int8_t> exp_vq(static_cast<size_t>(cells) * kh * hd, 0);
                std::vector<uint16_t> exp_ks(static_cast<size_t>(cells) * kh * groups, 0u);
                std::vector<uint16_t> exp_vs(static_cast<size_t>(cells) * kh * groups, 0u);
                auto ref_q64 = [&](const float* src, int8_t* dst_q, uint16_t& dst_s) {
                    float amax = 0.0f;
                    for (uint32_t t = 0; t < 64u; ++t) amax = std::fmax(amax, std::fabs(src[t]));
                    const uint16_t sb = f32_to_f16_ref(amax / 127.0f);
                    dst_s = sb;
                    const float sf = f16_to_f32_ref(sb);
                    for (uint32_t t = 0; t < 64u; ++t) {
                        int q = 0;
                        if (sf > 0.0f) {
                            const long r = std::lrintf(src[t] / sf);
                            q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                        }
                        dst_q[t] = static_cast<int8_t>(q);
                    }
                };
                for (uint32_t pos = 0; pos < n_pos; ++pos) {
                    const size_t pg = pos / static_cast<size_t>(ps);
                    const size_t off = pos % static_cast<size_t>(ps);
                    for (uint32_t h = 0; h < kh; ++h) {
                        const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                        const size_t sbase = (static_cast<size_t>(pos) * kh + h) * hd;
                        for (uint32_t g = 0; g < groups; ++g) {
                            ref_q64(&kf[sbase + g * 64u], &exp_kq[row * hd + g * 64u], exp_ks[row * groups + g]);
                            ref_q64(&vf[sbase + g * 64u], &exp_vq[row * hd + g * 64u], exp_vs[row * groups + g]);
                        }
                    }
                }
                std::vector<uint8_t> got_kq(exp_kq.size()), got_vq(exp_vq.size());
                std::vector<uint8_t> got_ks(exp_ks.size() * 2u), got_vs(exp_vs.size() * 2u);
                T_CHECK(conv.kv[li].k.read(got_kq.data(), 0, got_kq.size()));
                T_CHECK(conv.kv[li].v.read(got_vq.data(), 0, got_vq.size()));
                T_CHECK(conv.kv[li].k_scale.read(got_ks.data(), 0, got_ks.size()));
                T_CHECK(conv.kv[li].v_scale.read(got_vs.data(), 0, got_vs.size()));
                T_CHECK(std::memcmp(got_kq.data(), exp_kq.data(), got_kq.size()) == 0);
                T_CHECK(std::memcmp(got_vq.data(), exp_vq.data(), got_vq.size()) == 0);
                T_CHECK(std::memcmp(got_ks.data(), exp_ks.data(), got_ks.size()) == 0);
                T_CHECK(std::memcmp(got_vs.data(), exp_vs.data(), got_vs.size()) == 0);
            }
        }
    };

    // Single-layer sequential path (< 256 KiB threshold) across all 4 KV pack modes + alternate layout/conv_hist!
    run_case(/*n_gdn=*/1, /*n_qsa=*/1, /*n_pos=*/7, /*conv_hist=*/5, false, false, false, MK_HYBRID_KV_F16, 0);
    run_case(/*n_gdn=*/1, /*n_qsa=*/1, /*n_pos=*/7, /*conv_hist=*/3, true,  true,  false, MK_HYBRID_KV_Q8_0, 0);
    run_case(/*n_gdn=*/1, /*n_qsa=*/1, /*n_pos=*/7, /*conv_hist=*/3, true,  false, true,  MK_HYBRID_KV_F16, 1);
    run_case(/*n_gdn=*/1, /*n_qsa=*/1, /*n_pos=*/7, /*conv_hist=*/5, false, true,  true,  MK_HYBRID_KV_Q8_0, 1);

    // Multi-layer parallel path (>> 256 KiB threshold: 8 GDN + 4 QSA + MTP, non-page-multiple n_pos=131) across ALL 4 KV modes!
    run_case(/*n_gdn=*/8, /*n_qsa=*/4, /*n_pos=*/131, /*conv_hist=*/3, true,  true,  true,  MK_HYBRID_KV_F16, 0);
    run_case(/*n_gdn=*/8, /*n_qsa=*/4, /*n_pos=*/131, /*conv_hist=*/3, false, false, false, MK_HYBRID_KV_Q8_0, 0);
    run_case(/*n_gdn=*/8, /*n_qsa=*/4, /*n_pos=*/131, /*conv_hist=*/3, true,  false, true,  MK_HYBRID_KV_F16, 1);
    run_case(/*n_gdn=*/8, /*n_qsa=*/4, /*n_pos=*/131, /*conv_hist=*/3, false, true,  false, MK_HYBRID_KV_Q8_0, 1);

    // Negative 1: NaN F16 KV conformance fixture fails closed & leaves target untouched.
    {
        const auto nan_mhsp = read_raw_file(conf / "negative/mhsp_nan_f16_kv.mhsp");
        T_CHECK(!nan_mhsp.empty());
        strata::bridge::HybridGeometry geom{};
        SavedConversation conv;
        conv.live.ids = {777};
        Qwen4MhspHydrationMeta meta;
        std::string err;
        T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                    nan_mhsp.data(), nan_mhsp.size(), geom, Qwen4MhspOptions{}, 0,
                    MongrelKvPolicy{}, "mongrelkv:neg", conv, meta, err) != MongrelKvStatus::Ok);
        T_CHECK(conv.live.ids == std::vector<int32_t>({777}));
    }

    // Negative 2: Q8_0 -> FP16 overflow inside parallel multi-layer worker fails closed cleanly & atomically!
    {
        strata::bridge::HybridGeometry geom{};
        geom.n_layers = 8;
        geom.n_gdn = 4;
        geom.n_qsa = 4;
        geom.qsa_interval = 2;
        geom.gdn_hk = 2;
        geom.gdn_hv = 4;
        geom.gdn_dk = 64;
        geom.gdn_dv = 64;
        geom.conv_channels = 512;
        geom.conv_hist = 3;
        geom.qsa_kv_heads = 2;
        geom.qsa_head_dim = 128;
        geom.idx_dim = 0;
        geom.idx_block = 4;
        geom.d_embed = 128;
        geom.ple_hist = 9;
        geom.vocab = 1000;

        const uint32_t n_pos = 128;
        std::vector<int32_t> tok_hist(n_pos, 1);
        std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u, 0u);
        for (uint32_t i = 0; i < n_pos; ++i) tok_le[i * 4u] = 1u;

        const size_t gdn_state_elems = static_cast<size_t>(geom.gdn_hv) * geom.gdn_dk * geom.gdn_dv;
        const size_t gdn_conv_elems = static_cast<size_t>(geom.conv_channels) * geom.conv_hist;
        std::vector<float> zero_s(gdn_state_elems, 0.0f), zero_c(gdn_conv_elems, 0.0f);
        const size_t kv_elems = static_cast<size_t>(n_pos) * geom.qsa_kv_heads * geom.qsa_head_dim;
        const size_t kv_bytes = (kv_elems / 32u) * 34u;
        std::vector<uint8_t> ok_kv(kv_bytes, 0u), ovf_kv(kv_bytes, 0u);
        // Scale 0x7BFF (max finite FP16 = 65504.0) * quant 2 = 131008.0 -> finite in FP32, overflows FP16!
        ovf_kv[0] = 0xFFu;
        ovf_kv[1] = 0x7Bu;
        ovf_kv[2] = 2u;

        std::vector<float> ple_zero(static_cast<size_t>(geom.ple_hist) * geom.d_embed, 0.0f);
        std::vector<float> last_h(geom.d_embed, 0.0f);

        mk_mhsp_page_t mp{};
        mp.envelope.version = MK_HYBRID_VERSION_V1;
        mp.envelope.n_pos = n_pos;
        mp.envelope.tmax = n_pos;
        mongrelkv_sha256(tok_le.data(), tok_le.size(), mp.envelope.prefix_token_sha256);
        mp.header.hidden = geom.d_embed;
        mp.header.n_layers = geom.n_layers;
        mp.header.n_qsa = geom.n_qsa;
        mp.header.n_gdn = geom.n_gdn;
        mp.header.n_kv_heads = geom.qsa_kv_heads;
        mp.header.head_dim = geom.qsa_head_dim;
        mp.header.idx_hd = 0;
        mp.header.idx_kpool = 4;
        mp.header.ple_index = 1;
        mp.header.hc = 1;
        mp.header.gdn_nk = geom.gdn_hk;
        mp.header.gdn_nv = geom.gdn_hv;
        mp.header.gdn_dk = geom.gdn_dk;
        mp.header.gdn_dv = geom.gdn_dv;
        mp.header.gdn_dconv = 4;
        mp.header.ple_conv_k = 4;
        mp.header.ple_ngram = 3;
        mp.header.vocab = geom.vocab;
        mp.header.kv_type = MK_HYBRID_KV_Q8_0;

        std::vector<mk_mhsp_layer_t> rows;
        for (uint32_t l = 0; l < geom.n_layers; ++l) {
            mk_mhsp_layer_t lr{};
            lr.row.layer_id = static_cast<uint16_t>(l);
            lr.row.pool_stride = 1u;
            lr.row.n_pool = n_pos;
            if ((l & 1u) == 0u) {
                lr.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
                lr.row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
                lr.gdn_state = zero_s.data();
                lr.gdn_state_len = zero_s.size();
                lr.gdn_conv_state = zero_c.data();
                lr.gdn_conv_len = zero_c.size();
            } else {
                lr.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
                lr.row.presence = MK_MHSP_PRESENCE_KV;
                lr.k_bytes = (l == 5u) ? ovf_kv.data() : ok_kv.data();
                lr.v_bytes = ok_kv.data();
                lr.kv_bytes_len = kv_bytes;
            }
            rows.push_back(lr);
        }
        mp.layers = rows.data();
        mp.n_layer_rows = rows.size();
        mp.ple_conv = ple_zero.data();
        mp.ple_conv_len = ple_zero.size();
        mp.tok_hist = tok_hist.data();
        mp.tok_hist_len = tok_hist.size();
        mp.last_h_nextn = last_h.data();
        mp.last_h_nextn_len = last_h.size();

        uint8_t* wire = nullptr;
        size_t wire_len = 0;
        T_CHECK(mk_mhsp_encode(&mp, MK_RECURRENT_FP32, &wire, &wire_len) == MK_OK);
        struct WireGuard { uint8_t* p; ~WireGuard() { mk_free(p); } } wg{wire};

        SavedConversation conv;
        conv.live.ids = {888};
        Qwen4MhspHydrationMeta meta;
        std::string err;
        Qwen4MhspOptions opts;
        opts.target_kv_format = 0; // FP16 must fail closed on 131008.0 overflow!
        T_CHECK(mongrelkv_mhsp_to_saved_conversation(
                    wire, wire_len, geom, opts, 0, MongrelKvPolicy{},
                    "mongrelkv:ovf", conv, meta, err) == MongrelKvStatus::InvalidRequest);
        T_CHECK(conv.live.ids == std::vector<int32_t>({888}));
    }

    // Negative 3: Corrupted CRC32 / SHA-256 / combined checksum / .raw content_hash in mongrelkv_load_and_verify.
    {
        DirGuard dg{make_temp_dir("corrupt_dig")};
        T_CHECK(!dg.dir.empty());
        const auto page_b = read_raw_file(conf / "security/bound_page.mkkv");
        const auto raw_b = read_raw_file(conf / "security/bound_page.raw");
        const auto mf_b = read_raw_file(conf / "security/bound_page.manifest.json");
        T_CHECK(write_raw_file(dg.dir / "p.mkkv", page_b.data(), page_b.size()));
        T_CHECK(write_raw_file(dg.dir / "p.raw", raw_b.data(), raw_b.size()));
        T_CHECK(write_raw_file(dg.dir / "p.manifest.json", mf_b.data(), mf_b.size()));

        MongrelKvPolicy pol;
        pol.allowed_dirs = {dg.dir.string()};
        pol.hmac_key = "mongrelkv-conformance-bundle-key";
        pol.require_hmac = true;

        MongrelKvLoadRequest req;
        req.page_path = "p.mkkv";
        req.check_crc32 = true;
        req.expected_crc32 = mongrelkv_crc32(page_b.data(), page_b.size()) ^ 1u;
        MongrelKvLoadedPage out;
        std::string err;
        T_CHECK(mongrelkv_load_and_verify(pol, req, out, err) == MongrelKvStatus::SecurityViolation);

        req.check_crc32 = false;
        req.expected_sha256 = std::string(64, '0');
        T_CHECK(mongrelkv_load_and_verify(pol, req, out, err) == MongrelKvStatus::SecurityViolation);

        // Corrupt .raw byte -> content_hash mismatch MUST fail closed with SecurityViolation!
        std::vector<uint8_t> bad_raw = raw_b;
        bad_raw[0] ^= 0x01u;
        T_CHECK(write_raw_file(dg.dir / "p.raw", bad_raw.data(), bad_raw.size()));
        req.expected_sha256.clear();
        T_CHECK(mongrelkv_load_and_verify(pol, req, out, err) == MongrelKvStatus::SecurityViolation);
    }
    ++g_passed;
}

std::vector<uint8_t> build_generic_global_mkkv(uint16_t version,
                                               uint16_t n_kv_heads,
                                               uint32_t n_tokens,
                                               const std::vector<uint16_t>& layer_ids,
                                               uint16_t head_dim,
                                               uint8_t v1_is_global = 1u) {
    auto push_u16 = [](std::vector<uint8_t>& b, uint16_t v) {
        b.push_back(static_cast<uint8_t>(v & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    };
    auto push_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
        b.push_back(static_cast<uint8_t>(v & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    };
    std::vector<uint8_t> out;
    out.insert(out.end(), {'M', 'K', 'K', 'V'});
    push_u16(out, version);
    out.push_back(8u);  // scope_id = 8 (generic_global)
    out.push_back(version == 1u ? 0u : 0xFFu);  // BF16 or mixed_v2
    push_u16(out, 0u);  // group_size = 0
    push_u16(out, n_kv_heads);
    push_u32(out, n_tokens);
    push_u16(out, static_cast<uint16_t>(layer_ids.size()));
    push_u16(out, 0u);  // flags = 0
    const uint32_t dlen = n_tokens * static_cast<uint32_t>(n_kv_heads) * static_cast<uint32_t>(head_dim) * 2u;
    for (uint16_t lid : layer_ids) {
        push_u16(out, lid);
        push_u16(out, head_dim);
        if (version == 1u) {
            out.push_back(v1_is_global);
            out.push_back(0u);
        } else {
            out.push_back(1u);  // v2 BF16
            out.push_back(0u);
            out.push_back(0u);
            out.push_back(0u);
        }
        push_u32(out, dlen);
        push_u32(out, dlen);
        push_u32(out, 0u);
        push_u32(out, 0u);
        // BF16 1.0 = 0x3F80
        for (uint32_t i = 0; i < dlen; i += 2u) {
            out.push_back(0x80u);
            out.push_back(0x3Fu);
        }
        for (uint32_t i = 0; i < dlen; i += 2u) {
            out.push_back(0x80u);
            out.push_back(0x3Fu);
        }
    }
    return out;
}

void test_gemma4_30l_60l_e2b_generic_global_and_fail_closed(const fs::path& conf) {
    const auto legacy_fa4 = read_raw_file(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    T_CHECK(!legacy_fa4.empty());

    SparseRopeConfig rope{};
    rope.style = SparseRopeStyle::Gemma4Proportional;
    rope.head_dim = 512;
    rope.rot_dim = 128;
    rope.freq_base = 1000000.0;
    rope.freq_scale = 1.0;

    // 1. Gemma 4 30L (26B-A4B): global [5,11,17,23,29] (2 global KV heads / 8 SWA KV heads)
    std::vector<SparseLayerConfig> cfgs30;
    for (uint16_t l = 0; l < 30; ++l) {
        const bool is_gl = ((l % 6u) == 5u);
        cfgs30.push_back({l, is_gl, static_cast<uint16_t>(is_gl ? 2u : 8u),
                          static_cast<uint16_t>(is_gl ? 512u : 256u), is_gl ? 0u : 512u});
    }
    SparseGlobalKvCache cache30(cfgs30, 64);
    std::string err;

    // CRITICAL: 24L fa_5_11_17_23 page MUST fail closed on 30L (layer 29 omitted)!
    T_CHECK(cache30.hydrate_mkkv(legacy_fa4.data(), legacy_fa4.size(), 0, 0, rope,
                                 "mongrelkv:salt30_legacy", false, err) ==
            MongrelKvStatus::UnsupportedArchitecture);
    T_CHECK(cache30.seq_len() == 0u);

    // Valid scope_id=8 generic_global v2 page for 30L succeeds (including non-zero pos_offset RoPE rebase!)
    const auto p30 = build_generic_global_mkkv(2u, 2u, 2u, {5, 11, 17, 23, 29}, 512u);
    T_CHECK(cache30.hydrate_mkkv(p30.data(), p30.size(), 8, 0, rope,
                                 "mongrelkv:salt30_ok", false, err) == MongrelKvStatus::Ok);
    T_CHECK(cache30.seq_len() == 10u);
    // strict_bolt_geometry=true MUST reject scope_id=8!
    T_CHECK(cache30.hydrate_mkkv(p30.data(), p30.size(), 0, 0, rope,
                                 "mongrelkv:salt30_strict", true, err) != MongrelKvStatus::Ok);

    // 2. Gemma 4 60L (31B): global [5,11,17,23,29,35,41,47,53,59] (4 global KV heads / 16 SWA KV heads)
    std::vector<SparseLayerConfig> cfgs60;
    for (uint16_t l = 0; l < 60; ++l) {
        const bool is_gl = ((l % 6u) == 5u);
        cfgs60.push_back({l, is_gl, static_cast<uint16_t>(is_gl ? 4u : 16u),
                          static_cast<uint16_t>(is_gl ? 512u : 256u), is_gl ? 0u : 512u});
    }
    SparseGlobalKvCache cache60(cfgs60, 64);
    // 24L page & 30L page MUST fail closed on 60L!
    T_CHECK(cache60.hydrate_mkkv(legacy_fa4.data(), legacy_fa4.size(), 0, 0, rope,
                                 "mongrelkv:salt60_24l", false, err) ==
            MongrelKvStatus::UnsupportedArchitecture);
    T_CHECK(cache60.hydrate_mkkv(p30.data(), p30.size(), 0, 0, rope,
                                 "mongrelkv:salt60_30l", false, err) ==
            MongrelKvStatus::UnsupportedArchitecture);
    const auto p60 = build_generic_global_mkkv(1u, 4u, 2u, {5, 11, 17, 23, 29, 35, 41, 47, 53, 59}, 512u);
    T_CHECK(cache60.hydrate_mkkv(p60.data(), p60.size(), 4, 0, rope,
                                 "mongrelkv:salt60_ok", false, err) == MongrelKvStatus::Ok);
    T_CHECK(cache60.seq_len() == 6u);

    // 3. Gemma 4 E2B: global [4, 9, 14] (1 global KV head) + negative wire checks
    std::vector<SparseLayerConfig> cfgs_e2b;
    for (uint16_t l = 0; l < 15; ++l) {
        const bool is_gl = ((l % 5u) == 4u);
        cfgs_e2b.push_back({l, is_gl, 1u, static_cast<uint16_t>(is_gl ? 512u : 256u), is_gl ? 0u : 512u});
    }
    SparseGlobalKvCache cache_e2b(cfgs_e2b, 32);
    const auto pe2b = build_generic_global_mkkv(2u, 1u, 2u, {4, 9, 14}, 512u);
    T_CHECK(cache_e2b.hydrate_mkkv(pe2b.data(), pe2b.size(), 0, 0, rope,
                                   "mongrelkv:salte2b_ok", false, err) == MongrelKvStatus::Ok);
    // Non-ascending layer_ids rejected
    const auto bad_order = build_generic_global_mkkv(2u, 1u, 1u, {9, 4, 14}, 512u);
    T_CHECK(cache_e2b.hydrate_mkkv(bad_order.data(), bad_order.size(), 0, 0, rope,
                                   "mongrelkv:salte2b_ord", false, err) != MongrelKvStatus::Ok);
    // v1 is_global==0 rejected
    const auto bad_v1 = build_generic_global_mkkv(1u, 1u, 1u, {4, 9, 14}, 512u, /*v1_is_global=*/0u);
    T_CHECK(cache_e2b.hydrate_mkkv(bad_v1.data(), bad_v1.size(), 0, 0, rope,
                                   "mongrelkv:salte2b_v1", false, err) != MongrelKvStatus::Ok);
    ++g_passed;
}

// ---- Group 11: Wave 2 regressions (strict CRC32 hex, warmup, C++ hydrated & GPU D2D caches) ----

void test_wave2_crc32_hex_warmup_and_hydrated_gpu_caches(const fs::path& conf) {
    // 1. Strict CRC32 hex parser (I3): accepts exact 1..8 hex digits (optional 0x/0X), rejects trailing garbage/signs/spaces/overflow.
    {
        uint32_t v = 0x12345678u;
        T_CHECK(mongrelkv_parse_crc32_hex("0", v) && v == 0u);
        T_CHECK(mongrelkv_parse_crc32_hex("deadbeef", v) && v == 0xDEADBEEFu);
        T_CHECK(mongrelkv_parse_crc32_hex("DEADBEEF", v) && v == 0xDEADBEEFu);
        T_CHECK(mongrelkv_parse_crc32_hex("0xdeadbeef", v) && v == 0xDEADBEEFu);
        T_CHECK(mongrelkv_parse_crc32_hex("0X00000001", v) && v == 1u);
        T_CHECK(mongrelkv_parse_crc32_hex("1a2b", v) && v == 0x1A2Bu);

        const std::string_view bad_cases[] = {
            "",
            "0x",
            "0X",
            " 1234",
            "1234 ",
            "+1234",
            "-1",
            "deadbeef!",
            "deadbeef0",
            "0x123456789",
            "1234g",
            "0x1234z",
            "1234\n",
            std::string_view("1234\0", 5),
        };
        for (const std::string_view bad : bad_cases) {
            uint32_t out = 0xA5A5A5A5u;
            T_CHECK_MSG(!mongrelkv_parse_crc32_hex(bad, out),
                        "expected strict hex rejection for: " + std::string(bad));
        }
    }

    // 2. Warmup idempotency & post-warmup digest parity (Issue 11).
    {
        mongrelkv_warmup();
        mongrelkv_warmup();
        const uint8_t check[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
        T_CHECK(mongrelkv_crc32(check, 9) == 0xCBF43926u);
        uint8_t d[32]{};
        mongrelkv_sha256(check, 9, d);
        uint8_t ref[32]{};
        mk_sha256(check, 9, ref);
        T_CHECK(std::memcmp(d, ref, 32) == 0);
    }

    // 3. C++ MongrelKvHydratedCache: TOCTOU-safe digest cache, hydrated SavedConversation LRU,
    //    opt-in immutable_page_cache + invalidation, and bounded eviction (I6/I7).
    {
        const auto mhsp = read_raw_file(conf / "positive/mhsp_v2_int8_g32.mhsp");
        T_CHECK(!mhsp.empty());

        mk_mhsp_page_t mp{};
        T_CHECK(mk_mhsp_decode(mhsp.data(), mhsp.size(), &mp) == MK_OK);
        strata::bridge::HybridGeometry geom{};
        geom.n_layers = mp.header.n_layers;
        geom.n_gdn = mp.header.n_gdn;
        geom.n_qsa = mp.header.n_qsa;
        geom.qsa_interval = mp.header.n_qsa > 0 ? (mp.header.n_layers / mp.header.n_qsa) : 4u;
        geom.gdn_hk = mp.header.gdn_nk;
        geom.gdn_hv = mp.header.gdn_nv;
        geom.gdn_dk = mp.header.gdn_dk;
        geom.gdn_dv = mp.header.gdn_dv;
        geom.conv_channels = 2u * mp.header.gdn_nk * mp.header.gdn_dk + mp.header.gdn_nv * mp.header.gdn_dv;
        geom.conv_hist = mp.header.gdn_dconv - 1u;
        geom.qsa_kv_heads = mp.header.n_kv_heads;
        geom.qsa_head_dim = mp.header.head_dim;
        geom.idx_dim = mp.header.idx_hd;
        geom.idx_block = mp.header.idx_kpool;
        geom.d_embed = mp.header.hidden;
        geom.ple_hist = mp.header.ple_index > 0u ? (mp.ple_conv_len / (mp.header.hc * mp.header.hidden)) : 0u;
        geom.vocab = mp.header.vocab;

        Qwen4MhspOptions opts;
        opts.ple_hc_dim = mp.header.hc * mp.header.hidden;
        opts.ple_conv_k = mp.header.ple_conv_k;
        opts.ple_ngram = mp.header.ple_ngram;
        opts.expect_ple_state = mp.header.ple_index > 0u;
        opts.has_mtp = mp.header.has_mtp != 0u;
        opts.verify_prefix_token_sha256 = true;
        opts.kv_page_size = 4;
        opts.target_kv_format = 0;

        char m_hex[65], t_hex[65], a_hex[65], p_hex[65];
        mk_hex_encode(mp.envelope.model_fingerprint, MK_SHA256_BYTES, m_hex);
        mk_hex_encode(mp.envelope.tokenizer_fingerprint, MK_SHA256_BYTES, t_hex);
        mk_hex_encode(mp.envelope.adapter_fingerprint, MK_SHA256_BYTES, a_hex);
        mk_hex_encode(mp.envelope.prefix_token_sha256, MK_SHA256_BYTES, p_hex);
        const uint32_t n_pos = mp.envelope.n_pos;
        const uint32_t tmax = mp.envelope.tmax;
        mk_mhsp_page_free(&mp);

        DirGuard dg{make_temp_dir("mk_hyd_cache")};
        T_CHECK(!dg.dir.empty());
        const fs::path page_p = dg.dir / "cached.mhsp";
        const fs::path raw_p = dg.dir / "cached.raw";
        const fs::path mf_p = dg.dir / "cached.manifest.json";

        const std::string raw_txt = "mhsp hydrated cache provenance bytes";
        uint8_t raw_sha[32]{}, comb_sha[32]{};
        mongrelkv_sha256(reinterpret_cast<const uint8_t*>(raw_txt.data()), raw_txt.size(), raw_sha);
        mk_combined_page_checksum(reinterpret_cast<const uint8_t*>(raw_txt.data()), raw_txt.size(),
                                  mhsp.data(), mhsp.size(), comb_sha);
        char raw_hex[65], comb_hex[65];
        mk_hex_encode(raw_sha, 32, raw_hex);
        mk_hex_encode(comb_sha, 32, comb_hex);

        const std::string mf =
            std::string("{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,") +
            "\"principal_scope\":[1,1],\"policy_generation\":1,\"transaction_generation\":1," +
            "\"valid_from_ts\":0,\"valid_to_ts\":0," +
            "\"content_hash\":\"" + raw_hex + "\"," +
            "\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"" + t_hex + "\"," +
            "\"token_ids\":[],\"byte_token_map\":[],\"embedder_fingerprint\":\"\"," +
            "\"representation_kind\":\"qwen4_hybrid_state\"," +
            "\"model_fingerprint\":\"" + m_hex + "\"," +
            "\"adapter_fingerprint\":\"" + a_hex + "\"," +
            "\"layer_set\":[],\"shape\":[],\"dtype\":\"fp32\",\"quantization\":\"none\"," +
            "\"position_contract\":\"prefix_only\",\"payload_reference\":\"cached.mhsp\"," +
            "\"checksum\":\"" + comb_hex + "\"," +
            "\"manifest_schema\":1,\"prefix_token_sha256\":\"" + p_hex + "\"," +
            "\"n_pos\":" + std::to_string(n_pos) +
            ",\"tmax\":" + std::to_string(tmax) +
            ",\"enable_thinking\":false,\"family\":\"qwen4\"}";

        T_CHECK(write_raw_file(page_p, mhsp.data(), mhsp.size()));
        T_CHECK(write_raw_file(raw_p, raw_txt.data(), raw_txt.size()));
        T_CHECK(write_raw_file(mf_p, mf.data(), mf.size()));

        const uint32_t expected_crc = mongrelkv_crc32(mhsp.data(), mhsp.size());
        uint8_t page_sha[32]{};
        mongrelkv_sha256(mhsp.data(), mhsp.size(), page_sha);
        char page_sha_hex[65];
        mk_hex_encode(page_sha, 32, page_sha_hex);

        MongrelKvPolicy pol;
        T_CHECK(!pol.immutable_page_cache);  // fail-safe default MUST be false!
        T_CHECK(pol.max_inline_bytes == 1024u * 1024u * 1024u);
        T_CHECK(pol.max_page_bytes == 1024u * 1024u * 1024u);
        T_CHECK(pol.hydrated_cache_max_bytes == 2ull * 1024ull * 1024ull * 1024ull);
        T_CHECK(pol.hydrated_cache_max_entries == 16u);
        T_CHECK(pol.gpu_cache_max_bytes == 2ull * 1024ull * 1024ull * 1024ull);
        pol.allowed_dirs = {dg.dir.string()};

        MongrelKvHydratedCache hcache(64u << 20, 8u);
        MongrelKvLoadRequest req;
        req.page_path = "cached.mhsp";
        req.tenant_id = "alice";
        req.check_crc32 = true;
        req.expected_crc32 = expected_crc;
        req.expected_sha256 = page_sha_hex;

        std::shared_ptr<const SavedConversation> c1, c2, c_bob;
        MongrelKvVerifiedMeta v1, v2, v_bob;
        Qwen4MhspHydrationMeta m1, m2, m_bob;
        std::string err;

        T_CHECK_MSG(hcache.hydrate_mhsp_cached(pol, req, geom, opts, c1, v1, m1, err) == MongrelKvStatus::Ok, err);
        T_CHECK(c1 != nullptr && c1->mongrel_kv_isolated);
        T_CHECK(c1->cache_salt.rfind("mongrelkv:", 0) == 0);
        {
            const auto st = hcache.stats();
            T_CHECK(st.disk_digest_misses == 1u && st.disk_digest_hits == 0u);
            T_CHECK(st.hydrated_misses == 1u && st.hydrated_hits == 0u);
            T_CHECK(st.hydrated_entries == 1u && st.hydrated_bytes > 0u);
        }

        // Second call: stat-verified hydrated-first fast path hits with ZERO disk read (exact same shared_ptr!).
        T_CHECK_MSG(hcache.hydrate_mhsp_cached(pol, req, geom, opts, c2, v2, m2, err) == MongrelKvStatus::Ok, err);
        T_CHECK(c2.get() == c1.get());
        {
            const auto st = hcache.stats();
            T_CHECK(st.stat_fast_path_hits == 1u && st.hydrated_hits == 1u);
            T_CHECK(st.disk_reads == 1u);
            T_CHECK(st.immutable_path_hits == 0u);
        }

        // Per-request CRC32 / SHA-256 mismatch MUST still fail closed on warm stat-verified hit!
        {
            MongrelKvLoadRequest bad_crc = req;
            bad_crc.expected_crc32 = expected_crc ^ 1u;
            std::shared_ptr<const SavedConversation> ignored;
            T_CHECK(hcache.hydrate_mhsp_cached(pol, bad_crc, geom, opts, ignored, v2, m2, err) ==
                    MongrelKvStatus::SecurityViolation);

            MongrelKvLoadRequest bad_sha = req;
            bad_sha.expected_sha256 = std::string(64, '0');
            T_CHECK(hcache.hydrate_mhsp_cached(pol, bad_sha, geom, opts, ignored, v2, m2, err) ==
                    MongrelKvStatus::SecurityViolation);
        }

        // strict_disk_reverify=true forces full disk re-read + re-hash!
        {
            MongrelKvPolicy pol_strict = pol;
            pol_strict.strict_disk_reverify = true;
            const uint64_t reads_before = hcache.stats().disk_reads;
            std::shared_ptr<const SavedConversation> c_strict;
            T_CHECK_MSG(hcache.hydrate_mhsp_cached(pol_strict, req, geom, opts, c_strict, v2, m2, err) ==
                            MongrelKvStatus::Ok,
                        err);
            T_CHECK(c_strict.get() == c1.get());
            T_CHECK(hcache.stats().disk_reads == reads_before + 1u);
        }

        // Tenant isolation: different tenant misses hydrated cache, falls back to disk + digest cache, gets distinct cache_salt!
        {
            MongrelKvLoadRequest req_bob = req;
            req_bob.tenant_id = "bob";
            T_CHECK_MSG(hcache.hydrate_mhsp_cached(pol, req_bob, geom, opts, c_bob, v_bob, m_bob, err) ==
                            MongrelKvStatus::Ok,
                        err);
            T_CHECK(c_bob != nullptr && c_bob.get() != c1.get());
            T_CHECK(c_bob->cache_salt != c1->cache_salt);
            T_CHECK(hcache.stats().disk_digest_hits >= 1u);
            T_CHECK(hcache.stats().hydrated_misses == 2u);
        }

#if defined(__unix__) || defined(__APPLE__)
        // Symlink rejection via O_NOFOLLOW / AT_SYMLINK_NOFOLLOW in stat-verified path!
        {
            const fs::path sym_p = dg.dir / "sym_cached.mhsp";
            T_CHECK(::symlink(page_p.c_str(), sym_p.c_str()) == 0);
            MongrelKvLoadRequest req_sym = req;
            req_sym.page_path = "sym_cached.mhsp";
            std::shared_ptr<const SavedConversation> ignored;
            T_CHECK(hcache.hydrate_mhsp_cached(pol, req_sym, geom, opts, ignored, v2, m2, err) ==
                    MongrelKvStatus::SecurityViolation);
            fs::remove(sym_p);
        }

        // Same-size in-place O_WRONLY overwrite + utimensat() mtime restore -> ctime changes -> MUST detect corruption fail-closed!
        {
            struct stat st_orig{};
            T_CHECK(::stat(page_p.c_str(), &st_orig) == 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            std::vector<uint8_t> tampered = mhsp;
            tampered.back() ^= 0xFFu;
            const int wfd = ::open(page_p.c_str(), O_WRONLY);
            T_CHECK(wfd >= 0);
            size_t written = 0;
            while (written < tampered.size()) {
                const ssize_t nw = ::write(wfd, tampered.data() + written, tampered.size() - written);
                T_CHECK(nw > 0);
                written += static_cast<size_t>(nw);
            }
            ::close(wfd);
            struct timespec orig_ts[2];
#if defined(__APPLE__)
            orig_ts[0] = st_orig.st_atimespec;
            orig_ts[1] = st_orig.st_mtimespec;
#else
            orig_ts[0] = st_orig.st_atim;
            orig_ts[1] = st_orig.st_mtim;
#endif
            T_CHECK(::utimensat(AT_FDCWD, page_p.c_str(), orig_ts, 0) == 0);
            struct stat st_after{};
            T_CHECK(::stat(page_p.c_str(), &st_after) == 0);
            T_CHECK(st_after.st_ino == st_orig.st_ino && st_after.st_size == st_orig.st_size);
#if defined(__APPLE__)
            T_CHECK(st_after.st_mtimespec.tv_sec == st_orig.st_mtimespec.tv_sec &&
                    st_after.st_mtimespec.tv_nsec == st_orig.st_mtimespec.tv_nsec);
            T_CHECK(st_after.st_ctimespec.tv_sec != st_orig.st_ctimespec.tv_sec ||
                    st_after.st_ctimespec.tv_nsec != st_orig.st_ctimespec.tv_nsec);
#else
            T_CHECK(st_after.st_mtim.tv_sec == st_orig.st_mtim.tv_sec &&
                    st_after.st_mtim.tv_nsec == st_orig.st_mtim.tv_nsec);
            T_CHECK(st_after.st_ctim.tv_sec != st_orig.st_ctim.tv_sec ||
                    st_after.st_ctim.tv_nsec != st_orig.st_ctim.tv_nsec);
#endif
            const uint64_t ev_before = hcache.stats().stat_stale_evictions;
            MongrelKvLoadRequest req_no_pin;
            req_no_pin.page_path = "cached.mhsp";
            req_no_pin.tenant_id = "alice";
            std::shared_ptr<const SavedConversation> ignored;
            T_CHECK(hcache.hydrate_mhsp_cached(pol, req_no_pin, geom, opts, ignored, v2, m2, err) ==
                    MongrelKvStatus::SecurityViolation);
            T_CHECK(hcache.stats().stat_stale_evictions == ev_before + 1u);

            T_CHECK(write_raw_file(page_p, mhsp.data(), mhsp.size()));
            // Re-warm alice and test invalidate_tenant("bob") keeps alice warm with 0 disk reads!
            T_CHECK_MSG(hcache.hydrate_mhsp_cached(pol, req, geom, opts, c2, v2, m2, err) == MongrelKvStatus::Ok, err);
            hcache.invalidate_tenant("bob");
            const uint64_t reads_pre = hcache.stats().disk_reads;
            T_CHECK_MSG(hcache.hydrate_mhsp_cached(pol, req, geom, opts, c2, v2, m2, err) == MongrelKvStatus::Ok, err);
            T_CHECK(hcache.stats().disk_reads == reads_pre);
        }
#endif

        // Opt-in immutable_page_cache=true: hits without touching disk, enforces pins, and respects invalidation!
        {
            MongrelKvPolicy pol_imm = pol;
            pol_imm.immutable_page_cache = true;
            std::shared_ptr<const SavedConversation> ci1, ci2;
            T_CHECK_MSG(hcache.hydrate_mhsp_cached(pol_imm, req, geom, opts, ci1, v1, m1, err) == MongrelKvStatus::Ok,
                        err);
            const uint64_t imm_misses_before = hcache.stats().immutable_path_misses;
            T_CHECK(imm_misses_before >= 1u);

            // Tamper on disk WITHOUT invalidation -> immutable cache hit still serves verified snapshot.
            std::vector<uint8_t> tampered = mhsp;
            tampered.back() ^= 0xFFu;
            T_CHECK(write_raw_file(page_p, tampered.data(), tampered.size()));

            T_CHECK_MSG(hcache.hydrate_mhsp_cached(pol_imm, req, geom, opts, ci2, v2, m2, err) == MongrelKvStatus::Ok,
                        err);
            T_CHECK(ci2.get() == ci1.get());
            T_CHECK(hcache.stats().immutable_path_hits >= 1u);

            // Wrong CRC32 pin STILL fails closed even on immutable cache hit!
            MongrelKvLoadRequest bad_crc = req;
            bad_crc.expected_crc32 = expected_crc ^ 1u;
            std::shared_ptr<const SavedConversation> ignored;
            T_CHECK(hcache.hydrate_mhsp_cached(pol_imm, bad_crc, geom, opts, ignored, v2, m2, err) ==
                    MongrelKvStatus::SecurityViolation);

            // Explicit invalidation forces disk re-read and immediately catches the tampered file!
            const size_t dropped = hcache.invalidate_immutable_path_cache();
            T_CHECK(dropped >= 1u);
            MongrelKvLoadRequest req_no_pin;
            req_no_pin.page_path = "cached.mhsp";
            req_no_pin.tenant_id = "alice";
            T_CHECK(hcache.hydrate_mhsp_cached(pol_imm, req_no_pin, geom, opts, ignored, v2, m2, err) ==
                    MongrelKvStatus::SecurityViolation);

            T_CHECK(write_raw_file(page_p, mhsp.data(), mhsp.size()));
        }

        // Bounded LRU eviction: cap max_hydrated_entries = 1 -> second tenant evicts first cleanly!
        {
            MongrelKvHydratedCache tiny_cache(64u << 20, /*max_hydrated_entries=*/1u);
            std::shared_ptr<const SavedConversation> t1, t2;
            MongrelKvLoadRequest ra = req, rb = req;
            ra.tenant_id = "t1";
            rb.tenant_id = "t2";
            T_CHECK_MSG(tiny_cache.hydrate_mhsp_cached(pol, ra, geom, opts, t1, v1, m1, err) == MongrelKvStatus::Ok, err);
            T_CHECK_MSG(tiny_cache.hydrate_mhsp_cached(pol, rb, geom, opts, t2, v2, m2, err) == MongrelKvStatus::Ok, err);
            const auto st = tiny_cache.stats();
            T_CHECK(st.hydrated_entries == 1u);
            T_CHECK(st.evictions >= 1u);
        }
    }

    // 4. C++ MongrelKvGpuHydratedCache (I7): slab packing, bit-exact multi-span restore, two-phase fail-closed
    //    validation, headroom guard, copy-failure zero-leak rollback, and true LRU eviction!
    {
        struct MockGpuState {
            size_t live_allocs = 0;
            size_t total_allocs = 0;
            size_t total_frees = 0;
            size_t copy_calls = 0;
            size_t fail_on_copy = 0;  // 1-indexed copy call to fail (0 = never fail)
            size_t simulated_free_mem = 1024u << 20;
        } mock_state;

        MongrelKvDeviceOps ops{};
        ops.user = &mock_state;
        ops.alloc_fn = [](size_t bytes, void* user) -> void* {
            auto* st = static_cast<MockGpuState*>(user);
            void* p = std::malloc(bytes);
            if (p != nullptr) {
                ++st->live_allocs;
                ++st->total_allocs;
            }
            return p;
        };
        ops.free_fn = [](void* ptr, size_t, void* user) noexcept {
            auto* st = static_cast<MockGpuState*>(user);
            if (ptr != nullptr) {
                std::free(ptr);
                --st->live_allocs;
                ++st->total_frees;
            }
        };
        ops.copy_d2d_fn = [](void* dst, const void* src, size_t bytes, void* user) -> bool {
            auto* st = static_cast<MockGpuState*>(user);
            ++st->copy_calls;
            if (st->fail_on_copy != 0u && st->copy_calls == st->fail_on_copy) return false;
            std::memcpy(dst, src, bytes);
            return true;
        };
        ops.free_mem_fn = [](void* user) -> size_t {
            return static_cast<MockGpuState*>(user)->simulated_free_mem;
        };

        {
            MongrelKvGpuHydratedCache gcache(ops, /*max_bytes=*/64u << 20, /*max_entries=*/2u, /*min_headroom=*/1u << 20);
            T_CHECK(gcache.enabled());

            // Capture multi-span snapshot with awkward non-256-aligned sizes (17 B, 1025 B, 4096 B).
            std::vector<uint8_t> s1(17u), s2(1025u), s3(4096u);
            for (size_t i = 0; i < s1.size(); ++i) s1[i] = static_cast<uint8_t>(i * 7u + 3u);
            for (size_t i = 0; i < s2.size(); ++i) s2[i] = static_cast<uint8_t>(i * 13u + 11u);
            for (size_t i = 0; i < s3.size(); ++i) s3[i] = static_cast<uint8_t>(i * 29u + 5u);
            const std::vector<int32_t> ids1 = {10, 20, 30, 40};
            std::vector<MongrelKvGpuBufferSpan> src1 = {
                {s1.data(), s1.size()},
                {s2.data(), s2.size()},
                {s3.data(), s3.size()},
            };
            std::string err;
            T_CHECK_MSG(gcache.capture("k1", src1, ids1, err), err);
            T_CHECK(mock_state.live_allocs == 1u);

            // Restore into fresh buffers -> bit-exact parity + ids match!
            std::vector<uint8_t> d1(17u, 0xCCu), d2(1025u, 0xCCu), d3(4096u, 0xCCu);
            std::vector<MongrelKvGpuBufferSpan> dst1 = {
                {d1.data(), d1.size()},
                {d2.data(), d2.size()},
                {d3.data(), d3.size()},
            };
            std::vector<int32_t> got_ids;
            T_CHECK_MSG(gcache.lookup_and_restore("k1", dst1, got_ids, err), err);
            T_CHECK(d1 == s1 && d2 == s2 && d3 == s3);
            T_CHECK(got_ids == ids1);
            T_CHECK(gcache.stats().hits == 1u && gcache.stats().entries == 1u);

            // Two-phase validation: mismatched span size rejects BEFORE copying a single byte!
            std::vector<uint8_t> guard1(17u, 0xAAu), guard2(1024u, 0xAAu), guard3(4096u, 0xAAu);
            std::vector<MongrelKvGpuBufferSpan> bad_dst = {
                {guard1.data(), guard1.size()},
                {guard2.data(), guard2.size()},  // 1024 != 1025
                {guard3.data(), guard3.size()},
            };
            const size_t copies_before = mock_state.copy_calls;
            T_CHECK(!gcache.lookup_and_restore("k1", bad_dst, got_ids, err));
            T_CHECK(mock_state.copy_calls == copies_before);
            T_CHECK(guard1 == std::vector<uint8_t>(17u, 0xAAu));

            // Copy failure mid-capture frees slab cleanly (zero leak!).
            mock_state.fail_on_copy = mock_state.copy_calls + 2u;  // fail on 2nd span copy
            T_CHECK(!gcache.capture("k_fail", src1, ids1, err));
            T_CHECK(mock_state.live_allocs == 1u);
            mock_state.fail_on_copy = 0u;

            // VRAM headroom guard rejects capture cleanly and increments skipped_budget.
            mock_state.simulated_free_mem = 512u << 10;  // < 1 MiB min_headroom
            T_CHECK(!gcache.capture("k_headroom", src1, ids1, err));
            T_CHECK(gcache.stats().skipped_budget >= 1u);
            T_CHECK(mock_state.live_allocs == 1u);
            mock_state.simulated_free_mem = 1024u << 20;

            // True LRU eviction with max_entries = 2:
            // Capture k2 -> [k2(MRU), k1(LRU)]; lookup k1 -> [k1(MRU), k2(LRU)]; capture k3 -> evicts k2!
            std::vector<uint8_t> s2_a(32u, 0x22u), s3_a(32u, 0x33u);
            T_CHECK(gcache.capture("k2", {{s2_a.data(), s2_a.size()}}, {2}, err));
            T_CHECK(gcache.lookup_and_restore("k1", dst1, got_ids, err));
            T_CHECK(gcache.capture("k3", {{s3_a.data(), s3_a.size()}}, {3}, err));
            T_CHECK(gcache.stats().entries == 2u);
            T_CHECK(gcache.stats().evictions == 1u);

            std::vector<uint8_t> probe(32u, 0u);
            T_CHECK(!gcache.lookup_and_restore("k2", {{probe.data(), probe.size()}}, got_ids, err));  // evicted!
            T_CHECK(gcache.lookup_and_restore("k1", dst1, got_ids, err));                             // kept!
            T_CHECK(gcache.lookup_and_restore("k3", {{probe.data(), probe.size()}}, got_ids, err));   // kept!
            T_CHECK(probe == s3_a);
        }
        // Destructor MUST free 100% of device slabs!
        T_CHECK(mock_state.live_allocs == 0u);
        T_CHECK(mock_state.total_allocs == mock_state.total_frees && mock_state.total_allocs > 0u);
    }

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
    test_fast_crc32_and_sha256_parity();
    test_mhsp_pack_and_transpose_parity_and_negatives(conf);
    test_gemma4_30l_60l_e2b_generic_global_and_fail_closed(conf);
    test_wave2_crc32_hex_warmup_and_hydrated_gpu_caches(conf);

    std::printf("Strata MongrelKV tests: %s (%d groups passed, %d failed)\n",
                g_failed == 0 ? "PASS" : "FAIL", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
