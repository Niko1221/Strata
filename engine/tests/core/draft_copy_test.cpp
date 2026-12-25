// SPDX-License-Identifier: MIT
// tests/core/draft_copy_test.cpp - Standalone CPU unit tests for Wave 5-6
// STRATA_SPEC_SERIES_COUNTER=1 (self-generated repeating-series, advancing-counter,
// cyclic enum, and fixed-precision decimal wide speculative verification).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/spec/draft_controller.hpp"
#include "strata/spec/draft_copy.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using strata::spec::DraftController;
using strata::spec::DraftPolicy;
using strata::spec::SeriesCounterEngine;
using strata::spec::ShadowCodec;
using strata::spec::SuffixDrafter;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// Deterministic Qwen4-style BPE-like tokenizer (single-digit split by default, optional 2-digit merge).
struct SeriesTestCodec {
    std::vector<std::string> id_to_raw;
    std::unordered_map<std::string, int32_t> raw_to_id;
    int64_t piece_calls = 0;
    int64_t decode_calls = 0;
    int64_t encode_calls = 0;
    bool merge_digits_pair = false;
    bool corrupt_encode = false;

    int32_t intern(const std::string& raw) {
        const auto it = raw_to_id.find(raw);
        if (it != raw_to_id.end()) return it->second;
        const int32_t id = (int32_t) id_to_raw.size();
        id_to_raw.push_back(raw);
        raw_to_id.emplace(raw, id);
        return id;
    }

    SeriesTestCodec() {
        // Reserve 0..14 for punctuation so digits '0'..'9' sit at 15..24 (Qwen4 layout).
        for (int i = 0; i < 15; ++i) intern(std::string(1, (char) ('!' + i)));
        for (char d = '0'; d <= '9'; ++d) intern(std::string(1, d));
    }

    int32_t digit_id(int d) const { return 15 + d; }

    void reset_counters() { piece_calls = decode_calls = encode_calls = 0; }

    void encode_str(const char* data, size_t len, std::vector<int32_t>& out) {
        out.clear();
        auto is_alpha = [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        };
        size_t i = 0;
        while (i < len) {
            if (merge_digits_pair && i + 2 <= len &&
                data[i] >= '0' && data[i] <= '9' && data[i + 1] >= '0' && data[i + 1] <= '9') {
                out.push_back(intern(std::string(data + i, 2)));
                i += 2;
                continue;
            }
            if (data[i] >= '0' && data[i] <= '9') {
                out.push_back(intern(std::string(1, data[i])));
                ++i;
                continue;
            }
            if (data[i] == '\n') {
                if (i + 5 <= len && std::memcmp(data + i, "\n    ", 5) == 0) {
                    out.push_back(intern("\n    "));
                    i += 5;
                    continue;
                }
                if (i + 3 <= len && std::memcmp(data + i, "\n  ", 3) == 0) {
                    out.push_back(intern("\n  "));
                    i += 3;
                    continue;
                }
                out.push_back(intern("\n"));
                ++i;
                continue;
            }
            if (data[i] == '"' && i + 3 <= len && data[i + 1] == ':' && data[i + 2] == ' ') {
                out.push_back(intern("\": "));
                i += 3;
                continue;
            }
            if (data[i] == ' ') {
                if (i + 1 < len && is_alpha((unsigned char) data[i + 1])) {
                    size_t j = i + 2;
                    while (j < len && j - i < 16 && is_alpha((unsigned char) data[j])) ++j;
                    out.push_back(intern(std::string(data + i, j - i)));
                    i = j;
                    continue;
                }
                out.push_back(intern(" "));
                ++i;
                continue;
            }
            if (is_alpha((unsigned char) data[i])) {
                size_t j = i + 1;
                while (j < len && j - i < 16 && is_alpha((unsigned char) data[j])) ++j;
                out.push_back(intern(std::string(data + i, j - i)));
                i = j;
                continue;
            }
            out.push_back(intern(std::string(data + i, 1)));
            ++i;
        }
        if (corrupt_encode && !out.empty()) out[0] = intern("__CORRUPT__");
    }

    std::vector<int32_t> encode(const std::string& s) {
        std::vector<int32_t> v;
        encode_str(s.data(), s.size(), v);
        return v;
    }

    std::string decode(const int32_t* ids, size_t n) const {
        std::string out;
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] >= 0 && (size_t) ids[i] < id_to_raw.size()) out.append(id_to_raw[(size_t) ids[i]]);
        }
        return out;
    }

    ShadowCodec api() {
        ShadowCodec c;
        c.ctx = this;
        c.piece = [](void* ctx, int32_t id, const char** d, size_t* l) -> bool {
            auto* ec = static_cast<SeriesTestCodec*>(ctx);
            ++ec->piece_calls;
            if (id < 0 || (size_t) id >= ec->id_to_raw.size()) return false;
            *d = ec->id_to_raw[(size_t) id].data();
            *l = ec->id_to_raw[(size_t) id].size();
            return true;
        };
        c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
            auto* ec = static_cast<SeriesTestCodec*>(ctx);
            ++ec->decode_calls;
            out.clear();
            for (size_t i = 0; i < n; ++i) {
                if (ids[i] >= 0 && (size_t) ids[i] < ec->id_to_raw.size()) {
                    out.append(ec->id_to_raw[(size_t) ids[i]]);
                }
            }
            return true;
        };
        c.encode = [](void* ctx, const char* d, size_t l, std::vector<int32_t>& out) -> bool {
            auto* ec = static_cast<SeriesTestCodec*>(ctx);
            ++ec->encode_calls;
            ec->encode_str(d, l, out);
            return true;
        };
        return c;
    }
};

struct ReplayStats {
    int64_t rounds = 0;
    int64_t tokens = 0;
    int64_t sc_hits = 0;
    int64_t sc_prop = 0;
    int64_t sc_acc = 0;
    int64_t max_single_acc = 0;
};

ReplayStats run_replay(SuffixDrafter& sfx, const std::vector<int32_t>& prompt,
                       const std::vector<int32_t>& reply, int max_k) {
    sfx.reset();
    if (!prompt.empty()) {
        sfx.append(prompt.data(), prompt.size());
        sfx.set_prompt_len(prompt.size());
    }
    ReplayStats st{};
    if (reply.empty()) return st;
    sfx.append(reply[0]);
    size_t pos = 1;
    std::vector<int32_t> buf((size_t) max_k);
    while (pos < reply.size()) {
        const int want = (int) std::min<size_t>((size_t) max_k, reply.size() - pos);
        const int k = sfx.propose(want, buf.data());
        const int src = sfx.last_source();
        int a = 0;
        while (a < k && pos + (size_t) a < reply.size() && buf[(size_t) a] == reply[pos + (size_t) a]) ++a;
        if (k > 0) {
            sfx.observe(k, a);
            if (src == strata::spec::kSourceSeriesCounter) {
                ++st.sc_hits;
                st.sc_prop += k;
                st.sc_acc += a;
                if (a > st.max_single_acc) st.max_single_acc = a;
            }
        }
        const size_t commit = std::min<size_t>(reply.size() - pos, (size_t) a + 1);
        sfx.append(&reply[pos], commit);
        pos += commit;
        st.tokens += (int64_t) commit;
        ++st.rounds;
    }
    return st;
}

std::string build_rack_json(int count, bool pretty) {
    std::string s = pretty ? "[\n" : "[";
    for (int i = 1; i <= count; ++i) {
        char rid[16];
        std::snprintf(rid, sizeof rid, "RACK-%02d", i);
        if (i > 1) s += pretty ? ",\n" : ", ";
        if (pretty) {
            s += "  {\n"
                 "    \"rack_id\": \"" + std::string(rid) + "\",\n"
                 "    \"datacenter\": \"us-east-1\",\n"
                 "    \"power_kw\": 12.5,\n"
                 "    \"unit_count\": 42,\n"
                 "    \"status\": \"active\"\n"
                 "  }";
        } else {
            s += "{\"rack_id\": \"" + std::string(rid) + "\", \"datacenter\": \"us-east-1\", \"power_kw\": 12.5, \"status\": \"active\"}";
        }
    }
    s += pretty ? "\n]" : "]";
    return s;
}

void test_rack_inventory_12_and_carry() {
    std::printf("1. 12-object JSON rack inventory (RACK-01..RACK-12, carry 09->10, wide T=32/48/64)\n");
    SeriesTestCodec codec;
    const std::string prompt = "Generate a JSON array of 12 server rack inventory objects with no source rows.\n";
    const auto p_ids = codec.encode(prompt);

    for (bool pretty : {true, false}) {
        const std::string reply = build_rack_json(12, pretty);
        const auto r_ids = codec.encode(reply);

        SuffixDrafter sfx_off(3, 64, 8192);
        sfx_off.set_shadow_codec(codec.api());
        sfx_off.set_series_counter(false);
        const ReplayStats off32 = run_replay(sfx_off, p_ids, r_ids, 31);

        SuffixDrafter sfx_on(3, 64, 8192);
        sfx_on.set_shadow_codec(codec.api());
        sfx_on.set_series_counter(true);
        const ReplayStats on32 = run_replay(sfx_on, p_ids, r_ids, 31);
        const ReplayStats on48 = run_replay(sfx_on, p_ids, r_ids, 47);
        const ReplayStats on64 = run_replay(sfx_on, p_ids, r_ids, 63);

        const double al_off = (double) off32.tokens / (double) std::max<int64_t>(1, off32.rounds);
        const double al_32 = (double) on32.tokens / (double) std::max<int64_t>(1, on32.rounds);
        const double al_64 = (double) on64.tokens / (double) std::max<int64_t>(1, on64.rounds);
        std::printf("    [rack-%s] off_T32: AL=%.2f rounds=%lld | on_T32: AL=%.2f rounds=%lld max_acc=%lld | on_T64: AL=%.2f rounds=%lld max_acc=%lld\n",
                    pretty ? "pretty" : "compact",
                    al_off, (long long) off32.rounds,
                    al_32, (long long) on32.rounds, (long long) on32.max_single_acc,
                    al_64, (long long) on64.rounds, (long long) on64.max_single_acc);

        check(off32.sc_hits == 0, pretty ? "pretty rack default-off: 0 SeriesCounter hits" : "compact rack default-off: 0 SeriesCounter hits");
        const double sc_mean32 = (double) on32.sc_acc / (double) std::max<int64_t>(1, on32.sc_hits);
        check(on32.sc_hits >= 5 && on32.max_single_acc == 31 && sc_mean32 >= 25.0 && al_32 > al_off * 1.4,
              pretty ? "pretty rack T=32 accepts full 31-draft windows (mean>=25) and beats baseline"
                     : "compact rack T=32 accepts full 31-draft windows (mean>=25) and beats baseline");
        check(on48.max_single_acc == 47 && on64.max_single_acc == 63 && on64.rounds < on32.rounds,
              pretty ? "pretty rack T=48/64 spans multiple records in single verify window"
                     : "compact rack T=48/64 spans multiple records in single verify window");
    }

    // Explicit carry verification: feed RACK-01..RACK-09 and verify RACK-10 + RACK-11 in ONE 63-token proposal!
    {
        const std::string pfx = build_rack_json(9, false);
        const std::string pfx_open = pfx.substr(0, pfx.size() - 1); // drop trailing ']'
        const auto pfx_ids = codec.encode(pfx_open);
        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        sfx.append(p_ids.data(), p_ids.size());
        sfx.set_prompt_len(p_ids.size());
        sfx.append(pfx_ids.data(), pfx_ids.size());
        int32_t out[64]{};
        const int k = sfx.propose(63, out);
        const std::string dec = codec.decode(out, (size_t) k);
        check(k == 63 && sfx.last_source() == strata::spec::kSourceSeriesCounter &&
              dec.find("RACK-10") != std::string::npos && dec.find("RACK-11") != std::string::npos,
              "explicit 09->10->11 carry spans across multiple records in one 63-token proposal");

        // Mid-carry partial digit: feed "... RACK-1" after RACK-08, RACK-09 -> emits "0", ... RACK-11!
        const auto mid_ids = codec.encode(", {\"rack_id\": \"RACK-1");
        sfx.append(mid_ids.data(), mid_ids.size());
        int32_t mid_out[64]{};
        const int mk = sfx.propose(48, mid_out);
        const std::string mdec = codec.decode(mid_out, (size_t) mk);
        check(mk == 48 && sfx.last_source() == strata::spec::kSourceSeriesCounter &&
              mdec.compare(0, 2, "0\"") == 0 && mdec.find("RACK-11") != std::string::npos,
              "mid-carry partial digit ('RACK-1') completes '0\"' and chains to 'RACK-11'");
    }
}

void test_unpadded_and_arithmetic_strides() {
    std::printf("2. unpadded integers (1..20), arithmetic strides (+2, +5, +10), lists & tables\n");
    SeriesTestCodec codec;
    const auto p_ids = codec.encode("Emit a series:\n");

    // 2a) Unpadded 1..20 with carry 9 -> 10
    {
        std::string rep;
        for (int i = 1; i <= 20; ++i) rep += std::to_string(i) + "\n";
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 48);
        check(st.sc_hits >= 1 && st.sc_acc >= 35 && st.rounds <= 10,
              "unpadded 1..20 carries 9->10 cleanly in minimal rounds");
    }

    // 2b) Arithmetic stride +5 in JSONL records
    {
        std::string rep;
        for (int i = 0; i < 12; ++i) {
            rep += "{\"port\": " + std::to_string(8000 + i * 5) + ", \"proto\": \"tcp\"}\n";
        }
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        check(st.sc_hits >= 2 && st.max_single_acc >= 48,
              "JSONL arithmetic stride +5 (8000->8005->8010->...) fills wide windows");
    }

    // 2c) Arithmetic stride +10 and +2 together in Markdown table rows
    {
        std::string rep;
        for (int i = 1; i <= 12; ++i) {
            char row[128];
            std::snprintf(row, sizeof row, "| %02d | %d | %d | us-east-1 |\n", i, i * 2, i * 10);
            rep += row;
        }
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        check(st.sc_hits >= 2 && st.max_single_acc >= 50,
              "Markdown table with simultaneous +1 (padded), +2, and +10 strides");
    }

    // 2d) Numbered list with zero-padded IDs
    {
        std::string rep;
        for (int i = 1; i <= 12; ++i) {
            char line[96];
            std::snprintf(line, sizeof line, "%d. Server node-%02d (status: ready)\n", i, i);
            rep += line;
        }
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        check(st.sc_hits >= 2 && st.max_single_acc >= 50,
              "numbered list with dual counters (unpadded + zero-padded) accelerates");
    }

    // 2e) Partially-variable record (1 unpredictable wildcard field): predicts keys + counter, stops at wildcard
    {
        const char* names[] = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta"};
        std::string rep = "[";
        for (int i = 0; i < 6; ++i) {
            if (i > 0) rep += ", ";
            rep += "{\"rack_id\": \"RACK-0" + std::to_string(i + 1) +
                   "\", \"datacenter\": \"us-east-1\", \"owner\": \"" + names[i] +
                   "\", \"status\": \"active\"}";
        }
        rep += "]";
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 48);
        check(st.sc_hits >= 3 && st.sc_acc >= 40,
              "partially-variable record bridges across counter & constants and stops cleanly at wildcard");
    }
}

void test_single_digit_no_codec_and_merged_codec() {
    std::printf("3. pure token-ID single-digit substitution (no ShadowCodec) & merged-digit codec\n");

    // 3a) ZERO ShadowCodec, contiguous d0..d9 via set_numeric(d0)
    {
        constexpr int32_t D0 = 100; // '0'..'9' at 100..109
        constexpr int32_t OPEN = 500, KEY_ID = 501, COLON = 502, RACK = 503, DASH = 504;
        constexpr int32_t COMMA = 505, KEY_ST = 506, ACTIVE = 507, CLOSE = 508, SEP = 509;
        auto append_rec = [&](std::vector<int32_t>& v, int idx) {
            if (idx > 1) v.push_back(SEP);
            v.push_back(OPEN); v.push_back(KEY_ID); v.push_back(COLON);
            v.push_back(RACK); v.push_back(DASH);
            v.push_back(D0 + (idx / 10)); v.push_back(D0 + (idx % 10));
            v.push_back(COMMA); v.push_back(KEY_ST); v.push_back(COLON);
            v.push_back(ACTIVE); v.push_back(CLOSE);
        };
        std::vector<int32_t> hist;
        for (int i = 1; i <= 9; ++i) append_rec(hist, i);

        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_numeric(D0); // NO set_shadow_codec()!
        sfx.set_series_counter(true);
        sfx.append(hist.data(), hist.size());

        int32_t out[64]{};
        const int k = sfx.propose(39, out); // 3 full records (13 tokens each): RACK-10, RACK-11, RACK-12!
        std::vector<int32_t> expect;
        for (int i = 10; i <= 12; ++i) {
            expect.push_back(SEP);
            expect.push_back(OPEN); expect.push_back(KEY_ID); expect.push_back(COLON);
            expect.push_back(RACK); expect.push_back(DASH);
            expect.push_back(D0 + (i / 10)); expect.push_back(D0 + (i % 10));
            expect.push_back(COMMA); expect.push_back(KEY_ST); expect.push_back(COLON);
            expect.push_back(ACTIVE); expect.push_back(CLOSE);
        }
        bool exact = (k == 39 && sfx.last_source() == strata::spec::kSourceSeriesCounter);
        for (int i = 0; i < 39 && exact; ++i) {
            if (out[i] != expect[(size_t) i]) exact = false;
        }
        check(exact, "pure token-ID mode (no ShadowCodec, set_numeric) emits exact RACK-10..RACK-12 carry");
    }

    // 3b) ZERO ShadowCodec, non-contiguous digit token IDs via set_series_digit_tokens()
    {
        const int32_t custom_d[10] = {910, 821, 732, 643, 554, 465, 376, 287, 198, 99};
        constexpr int32_t K0 = 1001, K1 = 1002, K2 = 1003, K3 = 1004, K4 = 1005, K5 = 1006;
        auto push_rec = [&](std::vector<int32_t>& v, int n) {
            v.push_back(K0); v.push_back(K1); v.push_back(K2);
            v.push_back(custom_d[n / 10]); v.push_back(custom_d[n % 10]);
            v.push_back(K3); v.push_back(K4); v.push_back(K5);
        };
        std::vector<int32_t> seq;
        push_rec(seq, 8);
        push_rec(seq, 9);

        SuffixDrafter sfx(3, 64, 2048);
        sfx.set_series_digit_tokens(custom_d);
        sfx.set_series_counter(true);
        sfx.append(seq.data(), seq.size());
        int32_t out[32]{};
        const int k = sfx.propose(16, out);
        std::vector<int32_t> exp;
        push_rec(exp, 10);
        push_rec(exp, 11);
        bool exact = (k == 16 && sfx.last_source() == strata::spec::kSourceSeriesCounter);
        for (int i = 0; i < 16 && exact; ++i) if (out[i] != exp[(size_t) i]) exact = false;
        check(exact, "non-contiguous single-digit token IDs emit exact 08->09->10->11 without ShadowCodec");
    }

    // 3c) ShadowCodec with merged 2-digit BPE tokens ("01", "02", ..., "10") + round-trip check
    {
        SeriesTestCodec mcodec;
        mcodec.merge_digits_pair = true;
        const auto p_ids = mcodec.encode("Output rack array:\n");
        const auto r_ids = mcodec.encode(build_rack_json(12, false));
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(mcodec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 48);
        check(st.sc_hits >= 3 && st.max_single_acc >= 32,
              "merged 2-digit BPE ShadowCodec re-encodes with exact round-trip verification");
    }

    // 3d) Corrupt ShadowCodec encode fails tail-prefix check cleanly (falls back safely or abstains)
    {
        SeriesTestCodec bcodec;
        bcodec.merge_digits_pair = true;
        const auto p_ids = bcodec.encode("Output rack array:\n");
        const std::string pfx = build_rack_json(3, false);
        const auto r_ids = bcodec.encode(pfx.substr(0, pfx.size() - 1));
        bcodec.corrupt_encode = true;
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(bcodec.api());
        sfx.set_series_counter(true);
        sfx.append(p_ids.data(), p_ids.size());
        sfx.set_prompt_len(p_ids.size());
        sfx.append(r_ids.data(), r_ids.size());
        int32_t out[32]{};
        const int k = sfx.propose(16, out);
        check(k == 0 || sfx.last_source() != strata::spec::kSourceSeriesCounter,
              "corrupt ShadowCodec encode mismatch is cleanly rejected (never emits shifted tokens)");
    }
}

void test_cyclic_enums_and_decimal_progressions() {
    std::printf("4. cyclic period-2/3/4 enums and fixed-precision decimal progressions\n");
    SeriesTestCodec codec;
    const auto p_ids = codec.encode("Generate structured inventory:\n");

    // 4a) Period-2 alternating enums ("us-east-1"/"us-west-2" and "active"/"maintenance") + RACK-01..12
    {
        std::string rep = "[";
        for (int i = 1; i <= 12; ++i) {
            char rid[16];
            std::snprintf(rid, sizeof rid, "RACK-%02d", i);
            const char* dc = (i % 2 == 1) ? "us-east-1" : "us-west-2";
            const char* st_s = (i % 2 == 1) ? "active" : "maintenance";
            if (i > 1) rep += ", ";
            rep += "{\"rack_id\": \"" + std::string(rid) + "\", \"datacenter\": \"" + dc +
                   "\", \"status\": \"" + st_s + "\"}";
        }
        rep += "]";
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        std::printf("    [cyclic-p2] tokens=%lld rounds=%lld sc_hits=%lld sc_acc=%lld max_acc=%lld\n",
                    (long long) st.tokens, (long long) st.rounds, (long long) st.sc_hits,
                    (long long) st.sc_acc, (long long) st.max_single_acc);
        check(st.sc_hits >= 2 && st.max_single_acc == 63,
              "period-2 cyclic enums (us-east-1/us-west-2, active/maintenance) fill full 63-token windows");
    }

    // 4b) Period-3 cyclic enum ("bronze"/"silver"/"gold") alongside counter
    {
        const char* tiers[3] = {"bronze", "silver", "gold"};
        std::string rep = "[";
        for (int i = 1; i <= 12; ++i) {
            if (i > 1) rep += ", ";
            rep += "{\"id\": " + std::to_string(i) + ", \"tier\": \"" + tiers[(i - 1) % 3] +
                   "\", \"region\": \"eu-west-1\"}";
        }
        rep += "]";
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        check(st.sc_hits >= 2 && st.max_single_acc >= 48,
              "period-3 cyclic enum (bronze/silver/gold) locks cleanly and fills wide windows");
    }

    // 4c) Period-4 cyclic enum ("north"/"east"/"south"/"west")
    {
        const char* dirs[4] = {"north", "east", "south", "west"};
        std::string rep = "[";
        for (int i = 1; i <= 14; ++i) {
            if (i > 1) rep += ", ";
            rep += "{\"seq\": " + std::to_string(i) + ", \"dir\": \"" + dirs[(i - 1) % 4] +
                   "\", \"ok\": true}";
        }
        rep += "]";
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        check(st.sc_hits >= 2 && st.max_single_acc >= 48,
              "period-4 cyclic enum (north/east/south/west) locks cleanly and fills wide windows");
    }

    // 4d) Fixed-precision decimal progression 10.5 -> 11.0 -> 11.5 -> ... -> 16.0 (with ShadowCodec)
    {
        std::string rep = "[";
        for (int i = 0; i < 12; ++i) {
            const int scaled = 105 + i * 5; // 10.5, 11.0, 11.5, ...
            if (i > 0) rep += ", ";
            rep += "{\"slot\": " + std::to_string(i + 1) + ", \"kw\": " +
                   std::to_string(scaled / 10) + "." + std::to_string(scaled % 10) + "}";
        }
        rep += "]";
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        std::printf("    [dec-0.5] tokens=%lld rounds=%lld sc_hits=%lld sc_acc=%lld max_acc=%lld\n",
                    (long long) st.tokens, (long long) st.rounds, (long long) st.sc_hits,
                    (long long) st.sc_acc, (long long) st.max_single_acc);
        check(st.sc_hits >= 2 && st.max_single_acc == 63,
              "fixed-precision decimal 10.5->11.0->11.5->... fills full 63-token verify windows");
    }

    // 4e) Fixed-precision 2-decimal progression 0.10 -> 0.20 -> ... -> 0.90 -> 1.00 -> 1.10 (carry across '.')
    {
        std::string rep = "[";
        for (int i = 1; i <= 12; ++i) {
            const int scaled = i * 10; // 0.10 .. 1.20
            char buf[32];
            std::snprintf(buf, sizeof buf, "%d.%02d", scaled / 100, scaled % 100);
            if (i > 1) rep += ", ";
            rep += "{\"step\": " + std::to_string(i) + ", \"weight\": " + std::string(buf) + "}";
        }
        rep += "]";
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        check(st.sc_hits >= 2 && st.max_single_acc >= 48,
              "fixed-precision 0.10->0.20->...->0.90->1.00->1.10 carries cleanly across '.'");
    }

    // 4f) Pure token-ID decimal 10.5 -> 11.0 -> 11.5 WITHOUT ShadowCodec
    {
        constexpr int32_t D0 = 200, DOT = 600, L0 = 601, L1 = 602, L2 = 603, L3 = 604;
        auto push_dec = [&](std::vector<int32_t>& v, int scaled) {
            v.push_back(L0); v.push_back(L1);
            const std::string istr = std::to_string(scaled / 10);
            for (char c : istr) v.push_back(D0 + (c - '0'));
            v.push_back(DOT);
            v.push_back(D0 + (scaled % 10));
            v.push_back(L2); v.push_back(L3);
        };
        std::vector<int32_t> h;
        push_dec(h, 105); push_dec(h, 110); push_dec(h, 115);
        SuffixDrafter sfx(3, 64, 2048);
        sfx.set_numeric(D0); // NO ShadowCodec!
        sfx.set_series_counter(true);
        sfx.append(h.data(), h.size());
        int32_t out[32]{};
        const int k = sfx.propose(16, out);
        std::vector<int32_t> exp;
        push_dec(exp, 120); push_dec(exp, 125);
        bool exact = (k == 16 && sfx.last_source() == strata::spec::kSourceSeriesCounter);
        for (int i = 0; i < 16 && exact; ++i) if (out[i] != exp[(size_t) i]) exact = false;
        check(exact, "pure token-ID mode (no ShadowCodec) advances 10.5->11.0->11.5->12.0->12.5");
    }

    // 4g) IPv4 address negative guard: 192.0.2.1 -> 192.0.2.2 -> 192.0.2.3 advances 4th octet cleanly
    {
        std::string rep = "[";
        for (int i = 1; i <= 10; ++i) {
            if (i > 1) rep += ", ";
            rep += "{\"host\": \"h-" + std::to_string(i) + "\", \"ip\": \"192.0.2." + std::to_string(i) + "\"}";
        }
        rep += "]";
        const auto r_ids = codec.encode(rep);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 48);
        check(st.sc_hits >= 2 && st.max_single_acc >= 32,
              "IPv4 192.0.2.1..192.0.2.10 advances 4th octet cleanly (not misclassified as decimal)");
    }
}

void test_negative_controls_cooldown_and_default_off() {
    std::printf("5. negative controls (hard_prose/code), cooldown disarm, propose_after, policy & default-off\n");
    SeriesTestCodec codec;

    // 5a) Default-off invariance & env flag parsing
    {
        check(!strata::spec::parse_series_counter_flag(nullptr), "parse_series_counter_flag(nullptr) == false");
        check(!strata::spec::parse_series_counter_flag(""), "parse_series_counter_flag(\"\") == false");
        check(!strata::spec::parse_series_counter_flag("0"), "parse_series_counter_flag(\"0\") == false");
        check(!strata::spec::parse_series_counter_flag("2"), "parse_series_counter_flag(\"2\") == false");
        check(strata::spec::parse_series_counter_flag("1"), "parse_series_counter_flag(\"1\") == true");
        check(!strata::spec::parse_series_counter_override("0", true), "override(\"0\", true) == false");
        check(strata::spec::parse_series_counter_override(nullptr, true), "override(nullptr, true) honors fallback");

        check(!SuffixDrafter::series_counter_default(), "default process state has series_counter_default() == false");
        SuffixDrafter::set_series_counter_default(true);
        check(SuffixDrafter::series_counter_default(), "set_series_counter_default(true) enables when env unset");
#if defined(_WIN32)
        _putenv_s("STRATA_SPEC_SERIES_COUNTER", "0");
#else
        setenv("STRATA_SPEC_SERIES_COUNTER", "0", 1);
#endif
        check(!SuffixDrafter::series_counter_default(), "explicit STRATA_SPEC_SERIES_COUNTER=0 overrides fallback");
#if defined(_WIN32)
        _putenv_s("STRATA_SPEC_SERIES_COUNTER", "");
#else
        unsetenv("STRATA_SPEC_SERIES_COUNTER");
#endif
        SuffixDrafter::set_series_counter_default(false);
        SuffixDrafter sfx;
        check(!sfx.series_counter_enabled(), "new SuffixDrafter has series_counter_enabled() == false");
    }

    // 5b) Negative control: hard_prose (pure narrative + scattered numbers/dates) -> 0 false positives & 0 codec decode/encode
    {
        const std::string prose_p = "Discuss distributed consensus and historical milestones in detail.\n";
        std::string prose_r;
        const char* sents[] = {
            "Byzantine fault tolerance requires explicit quorum intersection so divergent replicas never commit conflicting state transitions. ",
            "In 1991, researchers formalized partial synchrony models; by 1992, practical state machine replication protocols gained traction. ",
            "Network partitions introduce unbounded message delays, forcing leaders to renew leases conservatively before acknowledging writes. ",
            "Operators audit logs from 01/02 and 01/03 to verify deterministic replay across heterogeneous storage tiers without silent drift. "
        };
        for (int i = 0; i < 16; ++i) {
            prose_r += sents[i % 4];
            if ((i & 3) == 3) prose_r += "\n\n";
        }
        const auto p_ids = codec.encode(prose_p);
        const auto r_ids = codec.encode(prose_r);
        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        codec.reset_counters();
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        check(st.sc_hits == 0, "hard_prose with scattered years/dates: 0 SeriesCounter false positives");
        check(codec.decode_calls == 0 && codec.encode_calls == 0,
              "hard_prose: 0 codec decode/encode calls (near-zero CPU overhead)");
    }

    // 5c) Negative control: pure C++ code (with braces and incrementing local vars) -> 0 false positives
    {
        const std::string code_p = "Write a C++ helper.\n";
        const std::string code_r =
            "int accumulate(const std::vector<int>& xs) {\n"
            "  int a = 1;\n"
            "  int b = 2;\n"
            "  int sum = 0;\n"
            "  for (size_t i = 0; i < xs.size(); ++i) {\n"
            "    if (xs[i] > a) sum += xs[i] * b;\n"
            "  }\n"
            "  return sum;\n"
            "}\n";
        const auto p_ids = codec.encode(code_p);
        const auto r_ids = codec.encode(code_r);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        codec.reset_counters();
        const ReplayStats st = run_replay(sfx, p_ids, r_ids, 63);
        check(st.sc_hits == 0 && codec.decode_calls == 0 && codec.encode_calls == 0,
              "C++ code negative control: 0 SeriesCounter hits and 0 codec decode/encode calls");
    }

    // 5d) Miss-cooldown disarm & backoff + propose_after non-mutation invariance
    {
        const auto p_ids = codec.encode("Generate racks:\n");
        const std::string pfx = build_rack_json(3, false);
        const auto r_ids = codec.encode(pfx.substr(0, pfx.size() - 1));
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_series_counter(true);
        sfx.append(p_ids.data(), p_ids.size());
        sfx.set_prompt_len(p_ids.size());
        sfx.append(r_ids.data(), r_ids.size());

        int32_t out[64]{};
        // First 2 consecutive 0-accept misses disarm for 16 rounds!
        int fired = 0;
        for (int miss = 0; miss < 2; ++miss) {
            const int k = sfx.propose(32, out);
            if (k > 0 && sfx.last_source() == strata::spec::kSourceSeriesCounter) {
                ++fired;
                sfx.observe(k, 0);
            }
        }
        check(fired == 2 && sfx.series_counter_cooldown() == 16,
              "2 consecutive 0-accept misses disarm SeriesCounter for 16 rounds");

        // Speculative propose_after during cooldown must abstain and NEVER burn cooldown ticks!
        const auto extra = codec.encode(", {\"rack_id\": \"RACK-04");
        const int saved_m = sfx.last_match(), saved_s = sfx.last_source();
        for (int i = 0; i < 8; ++i) {
            int pm = -1, ps = -1;
            (void) sfx.propose_after(extra.data(), (int) extra.size(), 32, out, &pm, &ps);
            check(ps != strata::spec::kSourceSeriesCounter && sfx.series_counter_cooldown() == 16 &&
                  sfx.last_match() == saved_m && sfx.last_source() == saved_s,
                  "propose_after abstains during cooldown without burning ticks or mutating state");
            break; // check remaining 7 silently
        }
        for (int i = 0; i < 7; ++i) {
            int pm = -1, ps = -1;
            (void) sfx.propose_after(extra.data(), (int) extra.size(), 32, out, &pm, &ps);
        }
        check(sfx.series_counter_cooldown() == 16, "7 extra propose_after calls left cooldown at exactly 16");

        int silenced = 0;
        for (int step = 0; step < 16; ++step) {
            (void) sfx.propose(32, out);
            if (sfx.last_source() != strata::spec::kSourceSeriesCounter) ++silenced;
        }
        const int k_rec = sfx.propose(32, out);
        check(silenced == 16 && k_rec > 0 && sfx.last_source() == strata::spec::kSourceSeriesCounter,
              "SeriesCounter stays disarmed for 16 rounds then recovers cleanly");

        // 2 more consecutive misses escalate backoff from 16 -> 32!
        sfx.observe(k_rec, 0);
        const int k_rec2 = sfx.propose(32, out);
        sfx.observe(k_rec2, 0);
        check(sfx.series_counter_cooldown() == 32, "repeated misses double cooldown backoff (16 -> 32)");

        // propose_after when armed: predicts exact tail continuation without mutating committed state!
        sfx.reset();
        sfx.append(p_ids.data(), p_ids.size());
        sfx.set_prompt_len(p_ids.size());
        const auto r2_ids = codec.encode(build_rack_json(2, false).substr(0, build_rack_json(2, false).size() - 1));
        sfx.append(r2_ids.data(), r2_ids.size());
        const auto spec_tail = codec.encode(", {\"rack_id\": \"RACK-0");
        int pm = 0, ps = 0;
        const size_t sz_before = sfx.size();
        const int pa_k = sfx.propose_after(spec_tail.data(), (int) spec_tail.size(), 48, out, &pm, &ps);
        const std::string pa_dec = codec.decode(out, (size_t) pa_k);
        check(pa_k == 48 && ps == strata::spec::kSourceSeriesCounter && pm == 24 &&
              sfx.size() == sz_before && sfx.last_source() == 0 &&
              pa_dec.compare(0, 2, "3\"") == 0 && pa_dec.find("RACK-04") != std::string::npos,
              "propose_after bridges speculative tail cleanly ('RACK-0' -> '3\"..RACK-04') without mutating state");
    }

    // 5e) Wide T=32/48/64 DraftPolicy + DraftController::offer veto-bypass + DFlash2 skip integration
    {
        DraftPolicy policy(64);
        uint64_t mask_lo = 0, mask_hi = 0;
        for (int t = 1; t <= 8; ++t) mask_lo |= (uint64_t{1} << t);
        for (int t : {16, 32, 48}) mask_lo |= (uint64_t{1} << t);
        mask_hi |= 1ull; // bit 64
        policy.set_sizes(mask_lo, mask_hi);

        std::vector<double> costs(64);
        for (int t = 1; t <= 64; ++t) costs[(size_t) (t - 1)] = 3.55 + 0.14 * (double) (t - 1);
        policy.set_fixed_costs(costs.data(), 64, 0);

        std::vector<int32_t> prop(63, 42);
        const int32_t disagree_draft = 999;

        // With series_counter disabled (copy=false): first-token mismatch vetoes proposal.
        const auto off_offer = DraftController::offer(
            policy, {prop.data(), 63, 24, strata::spec::kSourceSeriesCounter, false},
            {8, DraftController::Readiness::ready, &disagree_draft}, 63);
        check(!off_offer.eligible, "DraftController::offer vetoes disagreeing SeriesCounter when flag=false");

        // With series_counter enabled (copy=true): bypasses first-token veto and selects wide T=32 immediately!
        const auto on_offer = DraftController::offer(
            policy, {prop.data(), 63, 24, strata::spec::kSourceSeriesCounter, true},
            {8, DraftController::Readiness::ready, &disagree_draft}, 63);
        check(on_offer.eligible && on_offer.pick.lookup && on_offer.pick.t >= 32,
              "DraftController::offer bypasses veto and selects wide T>=32 window immediately");

        // After 2 accepted T=32 windows, DraftPolicy ramps all the way up to T=64!
        policy.observe(true, 32, 31, 24, costs[31]);
        policy.observe(true, 32, 31, 24, costs[31]);
        const auto wide_offer = DraftController::offer(
            policy, {prop.data(), 63, 24, strata::spec::kSourceSeriesCounter, true},
            {8, DraftController::Readiness::ready, &disagree_draft}, 63);
        check(wide_offer.eligible && wide_offer.pick.lookup && wide_offer.pick.t == 64,
              "DraftController::offer ramps cleanly up to full T=64 window after 2 accepted hits");

        // DFlash2 shadow-skip triggers for kSourceSeriesCounter (src=8, match=24 >= 8).
        check(strata::spec::skip_draft_for_shadow_lookup(true, 0, 8, 63, 24, strata::spec::kSourceSeriesCounter),
              "DFlash2 shadow-skip fires for SeriesCounter (src=8, match=24 >= 8)");
    }
}

}  // namespace

int main() {
    std::printf("draft_copy_test (Wave 5-6 STRATA_SPEC_SERIES_COUNTER)\n");
    test_rack_inventory_12_and_carry();
    test_unpadded_and_arithmetic_strides();
    test_single_digit_no_codec_and_merged_codec();
    test_cyclic_enums_and_decimal_progressions();
    test_negative_controls_cooldown_and_default_off();
    std::printf("draft_copy_test: %s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
