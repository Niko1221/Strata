// src/spec/draft_copy_test.cpp - unit, contract, adversarial, isolation, and optional suite replay tests
// for STRATA_DRAFT_COPY=1 (include/strata/spec/draft_copy.hpp + SuffixDrafter wiring).
#include "strata/spec/draft_copy.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using strata::spec::DraftCopyEngine;
using strata::spec::DraftPolicy;
using strata::spec::ShadowCodec;
using strata::spec::SuffixDrafter;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// Deterministic Qwen4-style BPE-like tokenizer for self-contained CPU unit & replay tests.
struct TestBpeCodec {
    std::vector<std::string> id_to_raw;
    std::vector<std::string> id_to_bpe;
    std::unordered_map<std::string, int32_t> raw_to_id;
    int64_t piece_calls = 0;
    int64_t decode_calls = 0;
    int64_t encode_calls = 0;
    bool merge_digits_pair = false;
    bool corrupt_first_encode_tok = false;

    static std::string to_gpt2_piece(const std::string& raw) {
        static uint32_t cp_of[256]{};
        static bool init = false;
        if (!init) {
            bool kept[256]{};
            for (int b = 0x21; b <= 0x7E; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
            for (int b = 0xA1; b <= 0xAC; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
            for (int b = 0xAE; b <= 0xFF; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
            int extra = 0;
            for (int b = 0; b < 256; ++b) {
                if (!kept[b]) cp_of[b] = (uint32_t) (256 + extra++);
            }
            init = true;
        }
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char c : raw) {
            const uint32_t cp = cp_of[c];
            if (cp < 0x80u) out.push_back((char) cp);
            else {
                out.push_back((char) (0xC0u | (cp >> 6)));
                out.push_back((char) (0x80u | (cp & 0x3Fu)));
            }
        }
        return out;
    }

    int32_t intern(const std::string& raw) {
        const auto it = raw_to_id.find(raw);
        if (it != raw_to_id.end()) return it->second;
        const int32_t id = (int32_t) id_to_raw.size();
        id_to_raw.push_back(raw);
        id_to_bpe.push_back(to_gpt2_piece(raw));
        raw_to_id.emplace(raw, id);
        return id;
    }

    TestBpeCodec() {
        for (int i = 0; i < 15; ++i) intern(std::string(1, (char) ('!' + i)));
        for (char d = '0'; d <= '9'; ++d) intern(std::string(1, d));
        for (const char* sp : {"<think>", "</think>", "<tool_call>", "</tool_call>"}) intern(sp);
    }

    void reset_counters() { piece_calls = decode_calls = encode_calls = 0; }

    void encode_str(const char* data, size_t len, std::vector<int32_t>& out) {
        out.clear();
        auto is_alnum = [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        };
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
            if (data[i] == '\r' && i + 1 < len && data[i + 1] == '\n') {
                out.push_back(intern("\r\n"));
                i += 2;
                continue;
            }
            if (data[i] == '\n') {
                if (i + 5 <= len && std::memcmp(data + i, "\n    ", 5) == 0) { out.push_back(intern("\n    ")); i += 5; continue; }
                if (i + 3 <= len && std::memcmp(data + i, "\n  ", 3) == 0) { out.push_back(intern("\n  ")); i += 3; continue; }
                if (i + 2 <= len && (data[i + 1] == ' ' || data[i + 1] == '-' || data[i + 1] == '+' || data[i + 1] == '\t')) {
                    out.push_back(intern(std::string(data + i, 2)));
                    i += 2;
                    continue;
                }
                out.push_back(intern("\n"));
                ++i;
                continue;
            }
            if (data[i] == '\\' && i + 1 < len &&
                (data[i + 1] == 'n' || data[i + 1] == '"' || data[i + 1] == '\\' || data[i + 1] == 't' || data[i + 1] == 'r')) {
                out.push_back(intern(std::string(data + i, 2)));
                i += 2;
                continue;
            }
            if (data[i] == '"' && i + 3 <= len && data[i + 1] == ':' && (data[i + 2] == ' ' || data[i + 2] == '\t')) {
                out.push_back(intern(std::string(data + i, 3)));
                i += 3;
                continue;
            }
            if (data[i] == ' ') {
                if (i + 4 <= len && std::memcmp(data + i, "    ", 4) == 0) { out.push_back(intern("    ")); i += 4; continue; }
                if (i + 2 <= len && data[i + 1] == ' ') { out.push_back(intern("  ")); i += 2; continue; }
                if (i + 1 < len && is_alpha((unsigned char) data[i + 1])) {
                    size_t j = i + 2;
                    while (j < len && j - i < 16 && is_alnum((unsigned char) data[j])) ++j;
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
                while (j < len && j - i < 16 && is_alnum((unsigned char) data[j])) ++j;
                out.push_back(intern(std::string(data + i, j - i)));
                i = j;
                continue;
            }
            out.push_back(intern(std::string(data + i, 1)));
            ++i;
        }
        if (corrupt_first_encode_tok && !out.empty()) out[0] = intern("__CORRUPT__");
    }

    std::vector<int32_t> encode(const std::string& s) {
        std::vector<int32_t> v;
        encode_str(s.data(), s.size(), v);
        return v;
    }

    ShadowCodec api() {
        ShadowCodec c;
        c.ctx = this;
        c.piece = [](void* ctx, int32_t id, const char** d, size_t* l) -> bool {
            auto* ec = static_cast<TestBpeCodec*>(ctx);
            ++ec->piece_calls;
            if (id < 0 || (size_t) id >= ec->id_to_bpe.size()) return false;
            *d = ec->id_to_bpe[(size_t) id].data();
            *l = ec->id_to_bpe[(size_t) id].size();
            return true;
        };
        c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
            auto* ec = static_cast<TestBpeCodec*>(ctx);
            ++ec->decode_calls;
            out.clear();
            for (size_t i = 0; i < n; ++i) {
                if (ids[i] >= 0 && (size_t) ids[i] < ec->id_to_raw.size()) out.append(ec->id_to_raw[(size_t) ids[i]]);
            }
            return true;
        };
        c.encode = [](void* ctx, const char* d, size_t l, std::vector<int32_t>& out) -> bool {
            auto* ec = static_cast<TestBpeCodec*>(ctx);
            ++ec->encode_calls;
            ec->encode_str(d, l, out);
            return true;
        };
        return c;
    }
};

struct HostSim {
    int64_t rounds = 0;
    int64_t tokens = 0;
    int64_t prop = 0;
    int64_t acc = 0;
    int64_t dc_hits = 0;
    int64_t dc_prop = 0;
    int64_t dc_acc = 0;
    int64_t num_acc = 0;
};

HostSim run_host_replay(SuffixDrafter& sfx, const std::vector<int32_t>& prompt,
                        const std::vector<int32_t>& reply, int max_k = 63, bool batch_order = false) {
    sfx.reset();
    if (batch_order) {
        sfx.set_prompt_len(prompt.size());
        sfx.append(prompt.data(), prompt.size());
    } else {
        sfx.append(prompt.data(), prompt.size());
        sfx.set_prompt_len(prompt.size());
    }
    HostSim s;
    if (reply.empty()) return s;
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
            s.prop += k;
            s.acc += a;
            if (src == strata::spec::kSourceDraftCopySchema || src == strata::spec::kSourceDraftCopySource) {
                ++s.dc_hits;
                s.dc_prop += k;
                s.dc_acc += a;
            } else if (src == 2) {
                s.num_acc += a;
            }
        }
        const size_t commit = std::min<size_t>(reply.size() - pos, (size_t) a + 1);
        sfx.append(&reply[pos], commit);
        pos += commit;
        s.tokens += (int64_t) commit;
        ++s.rounds;
    }
    return s;
}

void test_flags_and_contracts() {
    std::printf("1. flags, veto-bypass, and shadow-skip contracts\n");
    check(!strata::spec::parse_draft_copy_flag(nullptr), "parse_draft_copy_flag(nullptr) == false");
    check(!strata::spec::parse_draft_copy_flag(""), "parse_draft_copy_flag(\"\") == false");
    check(!strata::spec::parse_draft_copy_flag("0"), "parse_draft_copy_flag(\"0\") == false");
    check(!strata::spec::parse_draft_copy_flag("2"), "parse_draft_copy_flag(\"2\") == false");
    check(!strata::spec::parse_draft_copy_flag("10"), "parse_draft_copy_flag(\"10\") == false");
    check(!strata::spec::parse_draft_copy_flag("true"), "parse_draft_copy_flag(\"true\") == false");
    check(strata::spec::parse_draft_copy_flag("1"), "parse_draft_copy_flag(\"1\") == true");
    check(!strata::spec::parse_draft_copy_override("0", true), "parse_draft_copy_override(\"0\", true) overrides fallback to false");
    check(!strata::spec::parse_draft_copy_override("false", true), "parse_draft_copy_override(\"false\", true) overrides fallback to false");
    check(strata::spec::parse_draft_copy_override(nullptr, true), "parse_draft_copy_override(nullptr, true) honors fallback");
    check(strata::spec::parse_draft_copy_override("", true), "parse_draft_copy_override(\"\", true) honors fallback");
    check(strata::spec::parse_draft_copy_override("1", false), "parse_draft_copy_override(\"1\", false) enables");

    check(!SuffixDrafter::draft_copy_default(), "default process state has draft_copy_default() == false");
    {
        // Explicit STRATA_DRAFT_COPY=0 must override set_draft_copy_default(true).
        SuffixDrafter::set_draft_copy_default(true);
        check(SuffixDrafter::draft_copy_default(), "set_draft_copy_default(true) enables when env unset");
#if defined(_WIN32)
        _putenv_s("STRATA_DRAFT_COPY", "0");
#else
        setenv("STRATA_DRAFT_COPY", "0", 1);
#endif
        check(!SuffixDrafter::draft_copy_default(), "explicit STRATA_DRAFT_COPY=0 overrides set_draft_copy_default(true)");
#if defined(_WIN32)
        _putenv_s("STRATA_DRAFT_COPY", "");
#else
        unsetenv("STRATA_DRAFT_COPY");
#endif
        SuffixDrafter::set_draft_copy_default(false);
        check(!SuffixDrafter::draft_copy_default(), "restored draft_copy_default() == false");
    }
    {
        SuffixDrafter sfx;
        check(!sfx.draft_copy_enabled(), "new SuffixDrafter is default-off");
    }

    // Veto bypass rules: NEVER bypasses when off; only k>=2 and src in {2, 6, 7} when on.
    check(!strata::spec::draft_copy_veto_bypass(false, 6, 12), "veto bypass off when dc_enabled=false (src=6)");
    check(!strata::spec::draft_copy_veto_bypass(false, 7, 12), "veto bypass off when dc_enabled=false (src=7)");
    check(!strata::spec::draft_copy_veto_bypass(false, 2, 12), "veto bypass off when dc_enabled=false (src=2)");
    check(!strata::spec::draft_copy_veto_bypass(true, 1, 20), "veto bypass false for raw suffix (src=1)");
    check(!strata::spec::draft_copy_veto_bypass(true, 3, 20), "veto bypass false for ShadowSam json (src=3)");
    check(!strata::spec::draft_copy_veto_bypass(true, 4, 20), "veto bypass false for ShadowSam diff (src=4)");
    check(!strata::spec::draft_copy_veto_bypass(true, 5, 20), "veto bypass false for ShadowSam line (src=5)");
    check(!strata::spec::draft_copy_veto_bypass(true, 6, 1), "veto bypass false for 1-token DC proposal");
    check(strata::spec::draft_copy_veto_bypass(true, 6, 2), "veto bypass true for DC schema (src=6, k>=2)");
    check(strata::spec::draft_copy_veto_bypass(true, 7, 4), "veto bypass true for DC source (src=7, k>=2)");
    check(strata::spec::draft_copy_veto_bypass(true, 2, 4), "veto bypass true for auto numeric (src=2, k>=2)");

    // DFlash2 shadow-skip integration: k>=3 emits match=20 (skips DF2 when shadow_min=8); k==2 emits match=6 (no skip).
    check(strata::spec::skip_draft_for_shadow_lookup(true, 0, 8, 8, 20, strata::spec::kSourceDraftCopySchema),
          "DF2 shadow-skip triggers for DC schema (src=6, match=20 >= 8)");
    check(strata::spec::skip_draft_for_shadow_lookup(true, 0, 8, 12, 20, strata::spec::kSourceDraftCopySource),
          "DF2 shadow-skip triggers for DC source (src=7, match=20 >= 8)");
    check(!strata::spec::skip_draft_for_shadow_lookup(true, 0, 8, 2, 6, strata::spec::kSourceDraftCopySchema),
          "DF2 shadow-skip does NOT fire for short 2-tok DC proposal (match=6 < 8)");
}

void test_default_off_invariance_and_prose_guard() {
    std::printf("2. default-off invariance and zero-regression prose/code guards\n");
    TestBpeCodec codec;
    const std::string csv_prompt =
        "Convert this CSV to JSON array.\n"
        "id,region,sales\n"
        "101,north,420.5\n"
        "102,south,515.0\n"
        "103,east,310.25\n"
        "104,west,690.75\n";
    const std::string csv_reply =
        "[{\"id\": 101, \"region\": \"north\", \"sales\": 420.5}, "
        "{\"id\": 102, \"region\": \"south\", \"sales\": 515.0}, "
        "{\"id\": 103, \"region\": \"east\", \"sales\": 310.25}, "
        "{\"id\": 104, \"region\": \"west\", \"sales\": 690.75}]";
    const auto p_csv = codec.encode(csv_prompt);
    const auto r_csv = codec.encode(csv_reply);

    SuffixDrafter sfx_off(3, 64, 4096);
    sfx_off.set_shadow_codec(codec.api());
    sfx_off.set_draft_copy(false);
    codec.reset_counters();
    const HostSim sim_off = run_host_replay(sfx_off, p_csv, r_csv);
    check(sim_off.dc_hits == 0, "default-off: zero DraftCopy hits on CSV JSON");
    check(codec.decode_calls == 0 && codec.encode_calls == 0,
          "default-off: zero codec decode/encode calls on plain JSON");

    // Prose control: EVEN when prompt mentions JSON schema examples, prose reply must have ZERO decode/encode calls!
    const std::string prose_prompt =
        "Explain how JSON schemas like {\"properties\": {\"name\": {\"type\": \"string\"}}} work in distributed APIs.\n";
    std::string prose_reply;
    const char* paras[] = {
        "Distributed systems rely on explicit contracts so independent services evolve without breaking wire compatibility. ",
        "Schema validation catches missing fields, unexpected types, and accidental regressions early in integration pipelines. ",
        "Teams commonly pair versioned payload definitions with backward-compatible defaults and clear deprecation windows. ",
        "When consumers tolerate unknown optional attributes, producers can roll out new telemetry fields smoothly across clusters. "
    };
    for (int i = 0; i < 12; ++i) {
        prose_reply += paras[i % 4];
        prose_reply += "\n\n";
    }
    const auto p_prose = codec.encode(prose_prompt);
    const auto r_prose = codec.encode(prose_reply);
    SuffixDrafter sfx_on(3, 64, 8192);
    sfx_on.set_shadow_codec(codec.api());
    sfx_on.set_draft_copy(true);
    codec.reset_counters();
    const HostSim sim_prose = run_host_replay(sfx_on, p_prose, r_prose);
    check(sim_prose.dc_hits == 0 && sim_prose.num_acc == 0,
          "STRATA_DRAFT_COPY=1 on 4K+ prose (even with JSON in prompt): 0 DC/num hits");
    check(codec.decode_calls == 0 && codec.encode_calls == 0,
          "STRATA_DRAFT_COPY=1 on 4K+ prose: 0 codec decode/encode calls");

    // C++ code with `{\n` braces must NOT falsely arm JSON cue!
    const std::string cpp_prompt = "Write a helper function in C++.\n";
    const std::string cpp_reply =
        "int compute_sum(const std::vector<int>& xs) {\n"
        "  int total = 0;\n"
        "  for (int v : xs) {\n"
        "    if (v > 0) {\n"
        "      total += v;\n"
        "    }\n"
        "  }\n"
        "  return total;\n"
        "}\n";
    const auto p_cpp = codec.encode(cpp_prompt);
    const auto r_cpp = codec.encode(cpp_reply);
    codec.reset_counters();
    const HostSim sim_cpp = run_host_replay(sfx_on, p_cpp, r_cpp);
    check(sim_cpp.dc_hits == 0, "STRATA_DRAFT_COPY=1 on C++ `{\\n` code: 0 false JSON triggers");
    check(codec.decode_calls == 0 && codec.encode_calls == 0,
          "STRATA_DRAFT_COPY=1 on C++ code: 0 codec decode/encode calls");
}

void test_positive_controls() {
    std::printf("3. positive controls (CSV table, prompt schema, pretty+nested, tight JSON, ref list, auto digit0)\n");
    TestBpeCodec codec;

    // 3a) CSV-to-JSON multi-row chaining + exact batch_order equivalence + last-row boundary
    {
        std::string prompt = "Convert CSV to JSON array:\nid,region,dept,salary\n";
        std::string reply = "[";
        const char* regs[] = {"north", "south", "east", "west"};
        const char* depts[] = {"eng", "ops", "sales", "ml"};
        for (int r = 0; r < 16; ++r) {
            const int id = 1000 + r;
            const int sal = 90000 + r * 1250;
            prompt += std::to_string(id) + "," + regs[r % 4] + "," + depts[(r + 1) % 4] + "," + std::to_string(sal) + "\n";
            if (r > 0) reply += ", ";
            reply += "{\"id\": " + std::to_string(id) + ", \"region\": \"" + regs[r % 4] +
                     "\", \"dept\": \"" + depts[(r + 1) % 4] + "\", \"salary\": " + std::to_string(sal) + "}";
        }
        reply += "]";
        const auto p = codec.encode(prompt);
        const auto r = codec.encode(reply);

        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim s1 = run_host_replay(sfx, p, r, 63, /*batch_order=*/false);
        const HostSim s2 = run_host_replay(sfx, p, r, 63, /*batch_order=*/true);
        const double al = (double) s1.tokens / (double) std::max<int64_t>(1, s1.rounds);
        const double dc_acc_rate = (double) s1.dc_acc / (double) std::max<int64_t>(1, s1.dc_prop);
        std::printf("    [csv-table] tokens=%lld rounds=%lld AL=%.2f dc_acc=%.1f%% dc_hits=%lld\n",
                    (long long) s1.tokens, (long long) s1.rounds, al, 100.0 * dc_acc_rate, (long long) s1.dc_hits);
        check(s1.dc_hits > 0 && al >= 15.0 && dc_acc_rate >= 0.85,
              "CSV-to-JSON chained multi-row achieves AL>=15 and dc_acc>=85%");
        check(s1.rounds == s2.rounds && s1.acc == s2.acc && s1.dc_hits == s2.dc_hits,
              "batch sync order (set_prompt_len before append) matches CLI order identically");
    }

    // 3b) Prompt JSON-Schema `"properties"` Record #1 (toolcall)
    {
        const std::string prompt =
            "Call tool `create_ticket` with schema:\n"
            "{\"type\": \"object\", \"properties\": {\"title\": {\"type\": \"string\"}, "
            "\"priority\": {\"type\": \"integer\"}, \"owner\": {\"type\": \"string\"}, "
            "\"component\": {\"type\": \"string\"}}}\n";
        const std::string reply =
            "{\"title\": \"Fix cache flush\", \"priority\": 2, \"owner\": \"alice\", \"component\": \"kv-pool\"}";
        const auto p = codec.encode(prompt);
        const auto r = codec.encode(reply);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim s = run_host_replay(sfx, p, r);
        check(s.dc_hits >= 2 && s.dc_acc >= 6,
              "prompt JSON-Schema \"properties\" drafts Record #1 keys before any '}' closes");
    }

    // 3c) Pretty-printed 4-space JSON + nested array sub-objects + learned prompt anchors
    {
        std::string prompt = "Extract orders to pretty JSON.\nDocument:\n";
        std::string reply = "[\n";
        for (int i = 0; i < 6; ++i) {
            const std::string oid = "ORD-" + std::to_string(200 + i);
            const std::string cust = "Client_" + std::to_string(i);
            const std::string tot = std::to_string(50 + i * 15) + ".25";
            prompt += "Order " + oid + " for " + cust + ". Items: SKU-A x1, SKU-B x2. Total: " + tot + ".\n";
            if (i > 0) reply += ",\n";
            reply += "  {\n"
                     "    \"order_id\": \"" + oid + "\",\n"
                     "    \"customer\": \"" + cust + "\",\n"
                     "    \"items\": [\n"
                     "      {\"sku\": \"SKU-A\", \"qty\": 1},\n"
                     "      {\"sku\": \"SKU-B\", \"qty\": 2}\n"
                     "    ],\n"
                     "    \"total\": " + tot + "\n"
                     "  }";
        }
        reply += "\n]";
        const auto p = codec.encode(prompt);
        const auto r = codec.encode(reply);
        SuffixDrafter sfx(3, 64, 8192);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim s = run_host_replay(sfx, p, r);
        const double al = (double) s.tokens / (double) std::max<int64_t>(1, s.rounds);
        std::printf("    [pretty+nested] tokens=%lld rounds=%lld AL=%.2f dc_hits=%lld dc_acc=%lld\n",
                    (long long) s.tokens, (long long) s.rounds, al, (long long) s.dc_hits, (long long) s.dc_acc);
        check(s.dc_hits >= 6 && s.dc_acc >= 40 && al >= 4.0,
              "pretty-printed 4-space + nested items[] + learned prompt anchors accelerates");
    }

    // 3d) Tight JSON (`{"a":"x","b":1}` with no spaces after colon or comma)
    {
        const std::string prompt = "k,v\na1,10\na2,20\na3,30\na4,40\na5,50\n";
        const std::string reply =
            "[{\"k\":\"a1\",\"v\":10},{\"k\":\"a2\",\"v\":20},{\"k\":\"a3\",\"v\":30},{\"k\":\"a4\",\"v\":40},{\"k\":\"a5\",\"v\":50}]";
        const auto p = codec.encode(prompt);
        const auto r = codec.encode(reply);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim s = run_host_replay(sfx, p, r);
        check(s.dc_hits >= 2 && s.dc_acc >= 8, "tight JSON (no space after ':' or ',') preserves exact spacing");
    }

    // 3e) Comma-separated reference list (`Cities: ...`) + Record-1 template
    {
        const std::string prompt =
            "Cities: Austin, Boston, Chicago, Denver, ElPaso, Fresno, Geneva, Houston, Ithaca, Juneau\n"
            "Output JSON array of {idx, city}.\n";
        const std::string reply =
            "[{\"idx\": 1, \"city\": \"Austin\"}, {\"idx\": 2, \"city\": \"Boston\"}, "
            "{\"idx\": 3, \"city\": \"Chicago\"}, {\"idx\": 4, \"city\": \"Denver\"}, "
            "{\"idx\": 5, \"city\": \"ElPaso\"}, {\"idx\": 6, \"city\": \"Fresno\"}, "
            "{\"idx\": 7, \"city\": \"Geneva\"}, {\"idx\": 8, \"city\": \"Houston\"}]";
        const auto p = codec.encode(prompt);
        const auto r = codec.encode(reply);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim s = run_host_replay(sfx, p, r);
        check(s.dc_hits >= 4 && s.dc_acc >= 20, "comma-separated reference list copies cities monotonically");
    }

    // 3f) Auto-bound digit0 enables numeric_progression_draft without STRATA_SUFFIX_DIGIT0
    {
        const std::string prompt = "Count from 1 to 40 separated by newlines.\n";
        std::string reply;
        for (int i = 1; i <= 40; ++i) reply += std::to_string(i) + "\n";
        const auto p = codec.encode(prompt);
        const auto r = codec.encode(reply);

        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);  // note: set_numeric() NOT called!
        codec.reset_counters();
        const HostSim s = run_host_replay(sfx, p, r);
        const int64_t enc_first = codec.encode_calls;
        const HostSim s_second = run_host_replay(sfx, p, r);  // digit0 cached across reset()!
        check(s.num_acc >= 60 && s_second.num_acc >= 60,
              "auto-bound digit0 enables numeric_progression_draft without STRATA_SUFFIX_DIGIT0");
        check(enc_first == 1 && codec.encode_calls == 1,
              "auto-bound digit0 calls codec.encode once and caches across reset()");
    }

    // 3g) Non-single-digit tokenizer graceful fallback
    {
        TestBpeCodec pair_codec;
        pair_codec.merge_digits_pair = true;
        check(DraftCopyEngine::detect_digit0(pair_codec.api()) == -1,
              "non-single-digit tokenizer cleanly returns digit0 == -1");
    }

    // 3h) Special-character escaping in copied CSV cells (`"` and `\`)
    {
        const std::string prompt =
            "id,label,val\n"
            "1,a\"b,10\n"
            "2,c\\d,20\n"
            "3,e\"f,30\n"
            "4,g\\h,40\n";
        const std::string reply =
            "[{\"id\": 1, \"label\": \"a\\\"b\", \"val\": 10}, "
            "{\"id\": 2, \"label\": \"c\\\\d\", \"val\": 20}, "
            "{\"id\": 3, \"label\": \"e\\\"f\", \"val\": 30}, "
            "{\"id\": 4, \"label\": \"g\\\\h\", \"val\": 40}]";
        const auto p = codec.encode(prompt);
        const auto r = codec.encode(reply);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim s = run_host_replay(sfx, p, r);
        check(s.dc_hits >= 2 && s.dc_acc >= 10, "CSV string cells with '\"' and '\\\\' are JSON-escaped cleanly");
    }
}

void test_adversarial_and_isolation() {
    std::printf("4. adversarial, silence, isolation, swap, propose_after, and compaction controls\n");
    TestBpeCodec codec;

    // 4a) Adversarial non-matching JSON triggers online SilenceState cleanly
    {
        const std::string prompt =
            "{\"properties\": {\"alpha\": {\"type\": \"string\"}, \"beta\": {\"type\": \"string\"}, \"gamma\": {\"type\": \"string\"}}}\n";
        const auto p = codec.encode(prompt);
        const auto r0 = codec.encode("{\"alpha\": \"ok\"");
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        sfx.append(p.data(), p.size());
        sfx.set_prompt_len(p.size());
        sfx.append(r0.data(), r0.size());
        int32_t out[32];
        int fired = 0;
        for (int miss = 0; miss < 3; ++miss) {
            const int k = sfx.propose(16, out);
            if (k > 0 && (sfx.last_source() == 6 || sfx.last_source() == 7)) {
                ++fired;
                sfx.observe(k, 0);  // force 3 consecutive 0-accept misses
            }
        }
        int silenced_rounds = 0;
        for (int step = 0; step < 32; ++step) {
            (void) sfx.propose(16, out);
            if (sfx.last_source() != 6 && sfx.last_source() != 7) ++silenced_rounds;
        }
        const int k_after = sfx.propose(16, out);
        check(fired == 3 && silenced_rounds == 32, "adversarial JSON silences DraftCopy for 32 rounds after 3 zero-accepts");
        check(k_after > 0 && (sfx.last_source() == 6 || sfx.last_source() == 7),
              "DraftCopy recovers cleanly after silence cooldown");
    }

    // 4b) Session/slot reset isolation (Request A CSV JSON -> Request B prose + Request C different JSON)
    {
        const std::string pA = "id,code,val\n1,X1,10\n2,X2,20\n3,X3,30\n4,X4,40\n";
        const std::string rA = "[{\"id\": 1, \"code\": \"X1\", \"val\": 10}, {\"id\": 2, \"code\": \"X2\", \"val\": 20}]";
        const std::string pB = "Write a short paragraph about tides.\n";
        const std::string rB = "Ocean tides rise and fall twice each lunar day as gravitational forces pull water across coastal basins.\n";
        const std::string pC = "city,temp,wind\nOslo,4,12\nRome,22,5\nLima,19,8\nKiev,9,14\n";
        const std::string rC = "[{\"city\": \"Oslo\", \"temp\": 4, \"wind\": 12}, {\"city\": \"Rome\", \"temp\": 22, \"wind\": 5}]";

        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim sA = run_host_replay(sfx, codec.encode(pA), codec.encode(rA));
        codec.reset_counters();
        const HostSim sB = run_host_replay(sfx, codec.encode(pB), codec.encode(rB));
        const int64_t b_dec = codec.decode_calls;
        const int64_t b_enc = codec.encode_calls;
        const HostSim sC = run_host_replay(sfx, codec.encode(pC), codec.encode(rC));
        check(sA.dc_hits > 0 && sB.dc_hits == 0 && b_dec == 0 && b_enc == 0 && sC.dc_hits > 0,
              "reset() guarantees zero cross-request state leakage (JSON -> prose -> different JSON)");
    }

    // 4c) std::swap(sx, sfx) handoff preserves active DraftCopy state cleanly
    {
        const std::string pA = "id,code,val\n1,X1,10\n2,X2,20\n3,X3,30\n4,X4,40\n";
        const std::string rA = "[{\"id\": 1, \"code\": \"X1\", \"val\": 10}, {\"id\": 2, \"code\": \"";
        SuffixDrafter a(3, 64, 2048), b(3, 64, 2048);
        a.set_shadow_codec(codec.api());
        a.set_draft_copy(true);
        const auto pt = codec.encode(pA);
        const auto rt = codec.encode(rA);
        a.append(pt.data(), pt.size());
        a.set_prompt_len(pt.size());
        a.append(rt.data(), rt.size());
        std::swap(a, b);
        int32_t out[32];
        const int k = b.propose(16, out);
        check(k >= 3 && (b.last_source() == 6 || b.last_source() == 7) && !a.draft_copy_enabled(),
              "std::swap(slot_sfx, sfx) preserves DraftCopy state cleanly");
    }

    // 4d) propose_after() non-mutation invariance
    {
        const std::string pA = "id,code,val\n1,X1,10\n2,X2,20\n3,X3,30\n4,X4,40\n";
        const std::string rA = "Starting: ";
        const auto pt = codec.encode(pA);
        const auto rt = codec.encode(rA);
        const auto extra = codec.encode("{\"id\": 1, \"code\": \"X1\", \"val\": 10}");
        SuffixDrafter sfx(3, 64, 2048);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        sfx.append(pt.data(), pt.size());
        sfx.set_prompt_len(pt.size());
        sfx.append(rt.data(), rt.size());
        codec.reset_counters();
        int32_t out[16];
        int m_out = -1, s_out = -1;
        (void) sfx.propose_after(extra.data(), (int) extra.size(), 16, out, &m_out, &s_out);
        check(sfx.last_match() == 0 && sfx.last_source() == 0 && codec.decode_calls == 0,
              "propose_after() never mutates DraftCopy cue/state or committed last_source");
    }

    // 4e) Missing ShadowCodec graceful fallback
    {
        SuffixDrafter sfx(3, 64, 1024);
        sfx.set_draft_copy(true);
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 10, 11, 12};
        sfx.append(doc.data(), doc.size());
        sfx.set_prompt_len(6);
        int32_t out[8];
        const int k = sfx.propose(4, out);
        check(k == 4 && out[0] == 13 && out[2] == 15 && sfx.last_source() == 1,
              "missing ShadowCodec falls back cleanly to raw suffix lookup");
    }

    // 4f) BPE tail-prefix mismatch rejection
    {
        TestBpeCodec bad_codec;
        const std::string pA = "id,code,val\n1,X1,10\n2,X2,20\n3,X3,30\n4,X4,40\n";
        const std::string rA = "[{\"id\": 1, \"code\": \"X1\", \"val\": 10}, {\"id\": 2, \"code\": \"";
        const auto pt = bad_codec.encode(pA);
        const auto rt = bad_codec.encode(rA);
        bad_codec.corrupt_first_encode_tok = true;
        SuffixDrafter sfx(3, 64, 2048);
        sfx.set_shadow_codec(bad_codec.api());
        sfx.set_draft_copy(true);
        sfx.append(pt.data(), pt.size());
        sfx.set_prompt_len(pt.size());
        sfx.append(rt.data(), rt.size());
        int32_t out[16];
        const int k = sfx.propose(16, out);
        check(k == 0 || (sfx.last_source() != 6 && sfx.last_source() != 7),
              "BPE tail-prefix mismatch is cleanly rejected (never emits shifted tokens)");
    }

    // 4g) Malformed/deeply nested JSON & >64 KiB reply compaction (zero crash / OOB / UB)
    {
        const std::string bad_p = "{\"properties\": {\"k\": {\"type\": \"string\"}, \"v\": {\"type\": \"number\"}}}";
        std::string bad_r(48, '{');
        bad_r += "\"k\": \"unterminated\\\"\\\\";
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim sb = run_host_replay(sfx, codec.encode(bad_p), codec.encode(bad_r));
        check(sb.rounds > 0, "malformed & deeply nested JSON runs cleanly with zero crash");

        std::string big_p = "id,tag,score\n";
        std::string big_r = "[";
        for (int i = 0; i < 1600; ++i) {
            if (i < 60) big_p += std::to_string(i) + ",t" + std::to_string(i) + "," + std::to_string(i * 3) + "\n";
            if (i > 0) big_r += ", ";
            big_r += "{\"id\": " + std::to_string(i) + ", \"tag\": \"t" + std::to_string(i) +
                     "\", \"score\": " + std::to_string(i * 3) + "}";
        }
        big_r += "]";
        check(big_r.size() > DraftCopyEngine::kMaxReplyBytes, "compaction fixture exceeds kMaxReplyBytes (64 KiB)");
        const auto bp = codec.encode(big_p);
        const auto br = codec.encode(big_r);
        SuffixDrafter big_sfx(3, 64, bp.size() + br.size() + 256);
        big_sfx.set_shadow_codec(codec.api());
        big_sfx.set_draft_copy(true);
        const HostSim sbig = run_host_replay(big_sfx, bp, br, 32);
        check(sbig.tokens == (int64_t) br.size() - 1 && sbig.dc_hits > 0,
              ">64 KiB reply compaction runs cleanly without OOB/leak");
    }

    // 4h) Unconditional auto_digit0 reset in set_shadow_codec() even for identical ctx pointer
    {
        TestBpeCodec dyn_codec;
        const std::string p_cnt = "Count 1..20:\n";
        std::string r_cnt;
        for (int i = 1; i <= 20; ++i) r_cnt += std::to_string(i) + "\n";
        const auto p1 = dyn_codec.encode(p_cnt);
        const auto r1 = dyn_codec.encode(r_cnt);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(dyn_codec.api());
        sfx.set_draft_copy(true);
        const HostSim s_single = run_host_replay(sfx, p1, r1);
        // Reconfigure same codec object to multi-digit merges and re-attach with identical ctx pointer!
        dyn_codec.merge_digits_pair = true;
        sfx.set_shadow_codec(dyn_codec.api());
        const auto p2 = dyn_codec.encode(p_cnt);
        const auto r2 = dyn_codec.encode(r_cnt);
        const HostSim s_pair = run_host_replay(sfx, p2, r2);
        check(s_single.num_acc >= 20 && s_pair.num_acc == 0,
              "set_shadow_codec() unconditionally resets auto_digit0 even on same ctx pointer");
    }

    // 4i) Adversarial 256 KiB nested/unclosed JSON DoS prompt + 10K-comma CSV trap + head schema preservation
    {
        std::string dos_prompt =
            "{\"properties\": {\"ticket\": {\"type\": \"string\"}, \"sev\": {\"type\": \"integer\"}, \"owner\": {\"type\": \"string\"}}}\n";
        // Add a 10,000-comma CSV trap line and >256 KiB of unclosed nested `"properties"` blocks!
        for (int c = 0; c < 10000; ++c) dos_prompt += "c,";
        dos_prompt += "\n";
        while (dos_prompt.size() < 264000) {
            dos_prompt += "{\"properties\": {\"a\": {{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{";
        }
        const std::string dos_reply = "{\"ticket\": \"INC-99\", \"sev\": 1, \"owner\": \"ops\"}";
        const auto dp = codec.encode(dos_prompt);
        const auto dr = codec.encode(dos_reply);
        SuffixDrafter sfx(3, 64, dp.size() + dr.size() + 256);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const auto t0 = std::chrono::steady_clock::now();
        const HostSim sdos = run_host_replay(sfx, dp, dr, 32);
        const double dos_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("    [256KiB-dos] prompt_bytes=%zu elapsed_ms=%.1f dc_hits=%lld dc_acc=%lld\n",
                    dos_prompt.size(), dos_ms, (long long) sdos.dc_hits, (long long) sdos.dc_acc);
        check(dos_ms < 500.0 && sdos.dc_hits >= 1 && sdos.dc_acc >= 3,
              "256 KiB adversarial nested/unclosed JSON DoS + 10K-comma CSV runs linearly & preserves head schema");
    }

    // 4j) 32 KiB open string value inside JSON reply (incremental linear-time check in update_copier_kv)
    {
        const std::string p_open = "id,tag,val\n1,a,10\n2,b,20\n3,c,30\n4,d,40\n";
        std::string r_open = "{\"id\": 1, \"blob\": \"";
        r_open.append(32768, 'x');
        // Feed in ~64-byte tokens (simulating real BPE decode steps over an unclosed 32 KiB string)
        const auto po = codec.encode(p_open);
        std::vector<int32_t> ro = codec.encode("{\"id\": 1, \"blob\": \"");
        const int32_t chunk_tok = codec.intern(std::string(32, 'x'));
        for (int i = 0; i < 1024; ++i) ro.push_back(chunk_tok);  // 32,768 bytes open string!
        SuffixDrafter sfx(3, 64, po.size() + ro.size() + 256);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const auto t0 = std::chrono::steady_clock::now();
        const HostSim sopen = run_host_replay(sfx, po, ro, 16);
        const double open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("    [32KiB-open-str] tokens=%lld elapsed_ms=%.1f\n", (long long) sopen.tokens, open_ms);
        check(sopen.tokens == (int64_t) ro.size() - 1 && open_ms < 500.0,
              "32 KiB open JSON string advances kv_scanned_ linearly (<500ms even under ASan)");
    }

    // 4k) JSON scientific-notation exponents (1e5, -2.5E-3, 3.14e+2) & \r/\t/] delimiters + malformed number recovery
    {
        const std::string p_exp =
            "Extract readings.\nDocument:\n"
            "Reading R-1: val=1e5, drift=-2.5E-3, gain=3.14e+2.\n"
            "Reading R-2: val=2e6, drift=-1.2E-4, gain=6.28e+2.\n"
            "Reading R-3: val=3e7, drift=-4.0E-5, gain=9.42e+2.\n";
        const std::string r_exp =
            "[{\"id\": \"R-1\", \"val\": 1e5, \"drift\": -2.5E-3, \"gain\": 3.14e+2\r\n},\t"
            "{\"id\": \"R-2\", \"val\": 2e6, \"drift\": -1.2E-4, \"gain\": 6.28e+2\r\n},\t"
            "{\"id\": \"R-3\", \"val\": 3e7, \"drift\": -4.0E-5, \"gain\": 9.42e+2\r\n}]";
        const auto pe = codec.encode(p_exp);
        const auto re = codec.encode(r_exp);
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        const HostSim sexp = run_host_replay(sfx, pe, re);
        std::printf("    [exp-numbers] tokens=%lld rounds=%lld dc_hits=%lld dc_acc=%lld\n",
                    (long long) sexp.tokens, (long long) sexp.rounds, (long long) sexp.dc_hits, (long long) sexp.dc_acc);
        check(sexp.dc_hits >= 3 && sexp.dc_acc >= 12,
              "JSON scientific exponents (1e5/-2.5E-3/3.14e+2) & \\r/\\t/] delimiters copy cleanly");
    }

    // 4l) propose_on_tail across committed '}' (csv_row_done_ == true) and >= 2 CSV rows
    {
        const std::string p_csv =
            "Convert CSV to JSON:\n"
            "id,region,sales\n"
            "101,north,420\n"
            "102,south,515\n"
            "103,east,310\n"
            "104,west,690\n";
        const std::string r_done = "[{\"id\": 101, \"region\": \"north\", \"sales\": 420}, ";
        const auto pt = codec.encode(p_csv);
        const auto rt = codec.encode(r_done);
        std::vector<int32_t> hist = pt;
        hist.insert(hist.end(), rt.begin(), rt.end());
        const size_t plen = pt.size();
        const size_t clen = hist.size();

        DraftCopyEngine dc;
        int32_t out[32]{};
        int src = 0, match = 0;
        // Sync committed state through the closed '}' (sets csv_row_cursor_ = 1, csv_row_done_ = true).
        (void) dc.propose(hist, plen, clen, codec.api(), 16, out, src, match);

        // Speculative tail crosses row 102 and row 103 ('}' x 2) and opens row 104.
        const auto tail_2rows = codec.encode(
            "{\"id\": 102, \"region\": \"south\", \"sales\": 515}, "
            "{\"id\": 103, \"region\": \"east\", \"sales\": 310}, "
            "{\"id\": 104, \"region\": \"");
        std::vector<int32_t> spec_hist = hist;
        spec_hist.insert(spec_hist.end(), tail_2rows.begin(), tail_2rows.end());
        const int kt = dc.propose_on_tail(spec_hist, plen, clen, codec.api(), 16, out, src, match);
        std::string dec;
        if (kt > 0) codec.api().decode(codec.api().ctx, out, (size_t) kt, dec);
        check(kt >= 3 && (src == strata::spec::kSourceDraftCopySchema || src == strata::spec::kSourceDraftCopySource) &&
              dec.find("west") != std::string::npos && dec.find("690") != std::string::npos &&
              dec.find("south") == std::string::npos && dec.find("east") == std::string::npos,
              "propose_on_tail tracks multi-row '}' rolls past committed '}' (row 104 -> west/690)");

        // Committed CSV cursor remains unchanged at row 102 after speculative multi-row probe.
        const auto tail_1row = codec.encode("{\"id\": 102, \"region\": \"");
        std::vector<int32_t> spec_hist2 = hist;
        spec_hist2.insert(spec_hist2.end(), tail_1row.begin(), tail_1row.end());
        int32_t out2[32]{};
        int src2 = 0, match2 = 0;
        const int kt2 = dc.propose_on_tail(spec_hist2, plen, clen, codec.api(), 16, out2, src2, match2);
        std::string dec2;
        if (kt2 > 0) codec.api().decode(codec.api().ctx, out2, (size_t) kt2, dec2);
        check(kt2 >= 3 && dec2.find("south") != std::string::npos && dec2.find("515") != std::string::npos,
              "propose_on_tail leaves committed csv_row_cursor_ untouched at row 102");
    }

    // 4m) SilenceState::on_json_cue() wakes immediately when new committed JSON cues arrive
    {
        const std::string prompt =
            "{\"properties\": {\"alpha\": {\"type\": \"string\"}, \"beta\": {\"type\": \"string\"}, "
            "\"gamma\": {\"type\": \"string\"}}}\n";
        const auto pt = codec.encode(prompt);
        const auto r0 = codec.encode("{\"alpha\": \"ok\"");
        std::vector<int32_t> hist = pt;
        hist.insert(hist.end(), r0.begin(), r0.end());

        DraftCopyEngine dc;
        int32_t out[32]{};
        int src = 0, match = 0;
        int fired = 0;
        for (int miss = 0; miss < 3; ++miss) {
            const int k = dc.propose(hist, pt.size(), hist.size(), codec.api(), 16, out, src, match);
            if (k > 0) {
                ++fired;
                dc.observe(k, 0);
            }
        }
        check(fired == 3 && dc.is_silenced(), "3 zero-accept misses silence DraftCopy");
        // Without new committed tokens, propose() stays silenced.
        const int k_still = dc.propose(hist, pt.size(), hist.size(), codec.api(), 16, out, src, match);
        check(k_still == 0 && dc.is_silenced(), "silenced DraftCopy stays silent when no new JSON cue is committed");

        // Committing new JSON structural tokens ('"' and ':' outside string) wakes SilenceState via on_json_cue().
        const auto r1 = codec.encode(", \"beta\": \"ok\"");
        hist.insert(hist.end(), r1.begin(), r1.end());
        const int k_wake = dc.propose(hist, pt.size(), hist.size(), codec.api(), 16, out, src, match);
        std::string dec;
        if (k_wake > 0) codec.api().decode(codec.api().ctx, out, (size_t) k_wake, dec);
        check(!dc.is_silenced() && k_wake > 0 && dec.find("gamma") != std::string::npos,
              "SilenceState::on_json_cue() wakes immediately on newly committed JSON cues");
    }
}

void test_json_v2() {
    std::printf("5. opt-in STRATA_DRAFT_COPY_JSON_V2\n");
    TestBpeCodec codec;

    // 5a) Default-off invariance
    {
        SuffixDrafter sfx;
        check(!sfx.draft_copy_json_v2_enabled(), "default SuffixDrafter has draft_copy_json_v2_enabled() == false");
    }

    // 5b) JSON-v2 nested object close '}' -> parent next key + first key on nested '{' + 'null' primitive
    {
        const std::string prompt =
            "Return JSON matching schema:\n"
            "{\"type\": \"object\", \"properties\": {"
            "\"meta\": {\"type\": \"object\", \"properties\": {\"host\": {\"type\": \"string\"}, \"err\": {\"type\": \"null\"}}}, "
            "\"status\": {\"type\": \"string\"}, \"code\": {\"type\": \"integer\"}}}\n";
        const auto pt = codec.encode(prompt);
        // Right after `"meta": {`: json_v2 proposes first nested key `"host": "`!
        const auto r_open_nested = codec.encode("{\"meta\": {");
        SuffixDrafter sfx(3, 64, 4096);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(true);
        sfx.set_draft_copy_json_v2(true);
        sfx.append(pt.data(), pt.size());
        sfx.set_prompt_len(pt.size());
        sfx.append(r_open_nested.data(), r_open_nested.size());
        int32_t out[32]{};
        const int k1 = sfx.propose(16, out);
        std::string d1;
        if (k1 > 0) codec.api().decode(codec.api().ctx, out, (size_t) k1, d1);
        check(k1 >= 2 && (sfx.last_source() == 6 || sfx.last_source() == 7) &&
              d1.find("\"host\"") != std::string::npos,
              "JSON-v2 recursive schema proposes first key on nested '{'");

        // Right after `"err": null`: json_v2 closes nested '}' AND chains into parent's `, "status": "`!
        const auto r_nested_end = codec.encode("\"host\": \"srv1\", \"err\": null");
        sfx.append(r_nested_end.data(), r_nested_end.size());
        const int k2 = sfx.propose(16, out);
        std::string d2;
        if (k2 > 0) codec.api().decode(codec.api().ctx, out, (size_t) k2, d2);
        check(k2 >= 3 && d2.find("}, \"status\": \"") != std::string::npos,
              "JSON-v2 closes nested object '}' after null and chains parent's next key");
    }

    // 5c) JSON-v2 prompt example JSON (no formal "properties" schema) arms Record #1
    {
        const std::string prompt =
            "Output a JSON object following this example:\n"
            "{\"service\": \"auth\", \"region\": \"us-east\", \"healthy\": true}\n";
        const std::string reply = "{\"service\": \"billing\", \"region\": \"eu-west\", \"healthy\": false}";
        const auto pt = codec.encode(prompt);
        const auto rt = codec.encode(reply);
        SuffixDrafter sfx_off(3, 64, 4096);
        sfx_off.set_shadow_codec(codec.api());
        sfx_off.set_draft_copy(true);
        sfx_off.set_draft_copy_json_v2(false);
        const HostSim s_off = run_host_replay(sfx_off, pt, rt);

        SuffixDrafter sfx_v2(3, 64, 4096);
        sfx_v2.set_shadow_codec(codec.api());
        sfx_v2.set_draft_copy(true);
        sfx_v2.set_draft_copy_json_v2(true);
        const HostSim s_v2 = run_host_replay(sfx_v2, pt, rt);
        check(s_off.dc_hits == 0 && s_v2.dc_hits >= 2 && s_v2.dc_acc >= 6,
              "JSON-v2 learns example JSON schema from prompt on Record #1 (off stays 0)");
    }

    // 5d) JSON-v2 repeated constant-value field learner + instant invalidation on mismatch + reset isolation
    {
        const std::string prompt = "Generate 5 event records as JSON array.\n";
        const std::string reply =
            "[{\"id\": 1, \"currency\": \"USD\", \"verified\": true, \"err\": null, \"note\": \"a\"}, "
            "{\"id\": 2, \"currency\": \"USD\", \"verified\": true, \"err\": null, \"note\": \"b\"}, "
            "{\"id\": 3, \"currency\": \"USD\", \"verified\": true, \"err\": null, \"note\": \"c\"}, "
            "{\"id\": 4, \"currency\": \"USD\", \"verified\": true, \"err\": null, \"note\": \"d\"}, "
            "{\"id\": 5, \"currency\": \"EUR\", \"verified\": true, \"err\": null, \"note\": \"e\"}]";
        const auto pt = codec.encode(prompt);
        const auto rt = codec.encode(reply);

        SuffixDrafter sfx_v1(3, 64, 4096);
        sfx_v1.set_shadow_codec(codec.api());
        sfx_v1.set_draft_copy(true);
        sfx_v1.set_draft_copy_json_v2(false);
        const HostSim sim1 = run_host_replay(sfx_v1, pt, rt);

        SuffixDrafter sfx_v2(3, 64, 4096);
        sfx_v2.set_shadow_codec(codec.api());
        sfx_v2.set_draft_copy(true);
        sfx_v2.set_draft_copy_json_v2(true);
        const HostSim sim2 = run_host_replay(sfx_v2, pt, rt);
        std::printf("    [const-vals] v1 dc_acc=%lld rounds=%lld | v2 dc_acc=%lld rounds=%lld\n",
                    (long long) sim1.dc_acc, (long long) sim1.rounds,
                    (long long) sim2.dc_acc, (long long) sim2.rounds);
        check(sim2.dc_acc > sim1.dc_acc + 10 && sim2.rounds < sim1.rounds,
              "JSON-v2 repeated constant-value learner chains currency/verified/err across records");

        // After currency changes to EUR, constant learner invalidates currency while keeping verified/err.
        const auto after_eur = codec.encode(
            "[{\"id\": 1, \"currency\": \"USD\", \"verified\": true}, "
            "{\"id\": 2, \"currency\": \"USD\", \"verified\": true}, "
            "{\"id\": 3, \"currency\": \"EUR\", \"verified\": true}, "
            "{\"id\": 4, \"currency\": \"");
        sfx_v2.reset();
        sfx_v2.append(pt.data(), pt.size());
        sfx_v2.set_prompt_len(pt.size());
        sfx_v2.append(after_eur.data(), after_eur.size());
        int32_t out[32]{};
        const int k_inv = sfx_v2.propose(16, out);
        std::string dinv;
        if (k_inv > 0) codec.api().decode(codec.api().ctx, out, (size_t) k_inv, dinv);
        check(dinv.find("USD") == std::string::npos,
              "JSON-v2 constant-value learner invalidates immediately on value mismatch (no stale USD)");

        // 5e) Constant-value learner invalidates already-tracked key even when new value > 48B or table has 64 keys.
        {
            const std::string long_val(60, 'Z');
            const auto after_long = codec.encode(
                "[{\"id\": 1, \"tag\": \"OK\"}, "
                "{\"id\": 2, \"tag\": \"OK\"}, "
                "{\"id\": 3, \"tag\": \"" + long_val + "\"}, "
                "{\"id\": 4, \"tag\": \"");
            sfx_v2.reset();
            sfx_v2.append(pt.data(), pt.size());
            sfx_v2.set_prompt_len(pt.size());
            sfx_v2.append(after_long.data(), after_long.size());
            const int kl = sfx_v2.propose(16, out);
            std::string dlong;
            if (kl > 0) codec.api().decode(codec.api().ctx, out, (size_t) kl, dlong);
            check(dlong.find("OK") == std::string::npos,
                  "JSON-v2 constant-value learner invalidates tracked key when new value exceeds 48B");

            // Fill 64 distinct constant keys, then mutate key k0 -> k0 must still invalidate!
            std::string fill64 = "[{";
            for (int i = 0; i < 64; ++i) {
                if (i > 0) fill64 += ", ";
                fill64 += "\"k" + std::to_string(i) + "\": \"C" + std::to_string(i) + "\"";
            }
            fill64 += "}, {";
            for (int i = 0; i < 64; ++i) {
                if (i > 0) fill64 += ", ";
                fill64 += "\"k" + std::to_string(i) + "\": \"C" + std::to_string(i) + "\"";
            }
            fill64 += "}, {\"k0\": \"CHANGED\"}, {\"k0\": \"";
            const auto full64_ids = codec.encode(fill64);
            sfx_v2.reset();
            sfx_v2.append(pt.data(), pt.size());
            sfx_v2.set_prompt_len(pt.size());
            sfx_v2.append(full64_ids.data(), full64_ids.size());
            const int k64 = sfx_v2.propose(16, out);
            std::string d64;
            if (k64 > 0) codec.api().decode(codec.api().ctx, out, (size_t) k64, d64);
            check(d64.find("C0") == std::string::npos,
                  "JSON-v2 constant-value learner invalidates tracked key even when 64 keys are full");
        }
    }
}

// Optional end-to-end replay over suite_18_traces.txt using the REAL SuffixDrafter + DraftPolicy + veto bypass.
int run_replay_suite(const char* suite_path) {
    struct CaseData {
        std::string id, cat, cue, prompt_txt, reply_txt;
        std::vector<int32_t> prompt_ids, reply_ids;
    };
    TestBpeCodec codec;
    std::ifstream in(suite_path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open suite: %s\n", suite_path);
        return 2;
    }
    std::vector<CaseData> cases;
    std::string header;
    while (std::getline(in, header)) {
        if (header.empty()) continue;
        if (header.back() == '\r') header.pop_back();
        std::istringstream hs(header);
        std::string tag, id, cat, cue;
        size_t plen = 0, rlen = 0;
        if (!(hs >> tag >> id >> cat >> cue >> plen >> rlen) || tag != "CASE") continue;
        CaseData cd;
        cd.id = id; cd.cat = cat; cd.cue = cue;
        cd.prompt_txt.resize(plen);
        cd.reply_txt.resize(rlen);
        if (plen > 0) in.read(cd.prompt_txt.data(), (std::streamsize) plen);
        if (in.peek() == '\n') in.get();
        if (rlen > 0) in.read(cd.reply_txt.data(), (std::streamsize) rlen);
        if (in.peek() == '\n') in.get();
        cd.prompt_ids = codec.encode(cd.prompt_txt);
        cd.reply_ids = codec.encode(cd.reply_txt);
        cases.push_back(std::move(cd));
    }
    auto verify_ms = [](int T) {
        if (T <= 1) return 4.28;
        if (T <= 4) return 4.28 + 0.323 * (double) (T - 1);
        if (T <= 8) return 5.25 + 0.378 * (double) (T - 4);
        return 6.76 + 0.24 * (double) (T - 8);
    };
    auto domain_al = [](const std::string& cat, int nT) {
        if (nT == 4) {
            if (cat.find("prose") != std::string::npos) return 2.35;
            if (cat.find("code") != std::string::npos) return 2.95;
            if (cat.find("csv") != std::string::npos) return 2.40;
            return 3.10;
        }
        if (cat.find("prose") != std::string::npos) return 3.30;
        if (cat.find("code") != std::string::npos) return 4.70;
        if (cat.find("csv") != std::string::npos) return 3.10;
        return 4.50;
    };
    auto first_agrees = [](uint64_t seed, double al, int T) {
        double lo = 0.0, hi = 0.999;
        for (int it = 0; it < 24; ++it) {
            double mid = 0.5 * (lo + hi), s = 1.0, pw = 1.0;
            for (int k = 1; k < T; ++k) { pw *= mid; s += pw; }
            if (s < al) lo = mid; else hi = mid;
        }
        const double p1 = 0.5 * (lo + hi);
        uint64_t x = seed * 0x9E3779B97F4A7C15ull;
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33;
        return ((double) (x & 0xFFFFFFull) / (double) 0x1000000ull) < p1;
    };

    auto eval_case = [&](const CaseData& cd, bool dc_on, int nT, double draft_ms,
                         double& out_tps, int64_t& out_dc_hits, double& out_us) {
        SuffixDrafter::set_v2_default(true);
        SuffixDrafter::set_v3_default(true);
        SuffixDrafter sfx(3, 64, cd.prompt_ids.size() + cd.reply_ids.size() + 256);
        sfx.set_shadow_codec(codec.api());
        sfx.set_draft_copy(dc_on);
        sfx.append(cd.prompt_ids.data(), cd.prompt_ids.size());
        sfx.set_prompt_len(cd.prompt_ids.size());
        DraftPolicy policy(64);
        std::vector<double> ctab(64);
        for (int t = 1; t <= 64; ++t) ctab[(size_t) (t - 1)] = verify_ms(t) + draft_ms;
        policy.set_fixed_costs(ctab.data(), 64, 0);

        const double base_al = domain_al(cd.cat, nT);
        sfx.append(cd.reply_ids[0]);
        size_t pos = 1;
        double wall_ms = 0.0, cpu_us = 0.0, credit = 0.0;
        int64_t rounds = 0;
        out_dc_hits = 0;
        std::vector<int32_t> buf(63);
        while (pos < cd.reply_ids.size()) {
            const auto t0 = std::chrono::steady_clock::now();
            const int want = (int) std::min<size_t>(63, cd.reply_ids.size() - pos);
            int k = sfx.propose(want, buf.data());
            const int match = sfx.last_match();
            const int src = sfx.last_source();
            bool take_sfx = false;
            int T_use = nT;
            if (k > 0) {
                const bool s0_ok = (buf[0] == cd.reply_ids[pos]);
                const bool n0_ok = first_agrees(pos * 1315423911ull ^ (uint64_t) cd.reply_ids[pos], base_al, nT);
                const bool skip_df2 = (nT >= 8) && strata::spec::skip_draft_for_shadow_lookup(true, 0, 8, k, match, src);
                const bool veto_ok = skip_df2 || (s0_ok == n0_ok) ||
                                     strata::spec::draft_copy_veto_bypass(dc_on, src, k);
                if (veto_ok) {
                    const auto pk = policy.choose(nT, k, match);
                    if (pk.lookup && pk.t >= 2) {
                        take_sfx = true;
                        T_use = std::min(pk.t, want + 1);
                    }
                }
            }
            cpu_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (take_sfx) {
                const int prop_k = T_use - 1;
                int a = 0;
                while (a < prop_k && pos + (size_t) a < cd.reply_ids.size() && buf[(size_t) a] == cd.reply_ids[pos + (size_t) a]) ++a;
                sfx.observe(prop_k, a);
                if (src == 6 || src == 7) ++out_dc_hits;
                const bool skipped = (nT >= 8) && strata::spec::skip_draft_for_shadow_lookup(true, 0, 8, k, match, src);
                const double rms = verify_ms(T_use) + (skipped ? 0.0 : draft_ms);
                policy.observe(true, T_use, a, match, rms);
                wall_ms += rms;
                const size_t keep = std::min<size_t>(cd.reply_ids.size() - pos, (size_t) a + 1);
                sfx.append(&cd.reply_ids[pos], keep);
                pos += keep;
            } else {
                credit += base_al;
                const int keep = std::max(1, (int) credit);
                credit -= keep;
                const size_t adv = std::min<size_t>((size_t) keep, cd.reply_ids.size() - pos);
                const double rms = verify_ms(nT) + draft_ms;
                policy.observe(false, nT, (int) adv - 1, 0, rms);
                wall_ms += rms;
                sfx.append(&cd.reply_ids[pos], adv);
                pos += adv;
            }
            ++rounds;
        }
        out_tps = (double) cd.reply_ids.size() / (wall_ms / 1000.0);
        out_us = cpu_us / (double) std::max<int64_t>(1, rounds);
    };

    std::printf("%-24s %-12s %8s %8s %7s | %8s %8s %7s | %6s %6s\n",
                "case", "cat", "MTP_off", "MTP_on", "ratio", "DF2_off", "DF2_on", "ratio", "dcHit", "us/st");
    double json_mtp_off = 0, json_mtp_on = 0, json_df2_off = 0, json_df2_on = 0;
    int json_n = 0;
    int prose_false = 0;
    for (const auto& cd : cases) {
        double m0, m1, d0, d1, u0, u1, ud0, ud1;
        int64_t h0, h1, hd0, hd1;
        eval_case(cd, false, 4, 0.65, m0, h0, u0);
        eval_case(cd, true, 4, 0.65, m1, h1, u1);
        eval_case(cd, false, 8, 1.20, d0, hd0, ud0);
        eval_case(cd, true, 8, 1.20, d1, hd1, ud1);
        std::printf("%-24s %-12s %8.1f %8.1f %6.2fx | %8.1f %8.1f %6.2fx | %6lld %6.1f\n",
                    cd.id.c_str(), cd.cat.c_str(), m0, m1, m1 / m0, d0, d1, d1 / d0, (long long) h1, u1);
        if (cd.cat.find("c1_") == 0 && cd.cat != "c1_count" && cd.cat != "c1_csv_hard") {
            json_mtp_off += m0; json_mtp_on += m1;
            json_df2_off += d0; json_df2_on += d1;
            ++json_n;
        }
        if (cd.cat.find("prose") == 0 && (h1 > 0 || hd1 > 0 || m1 / m0 < 0.99 || d1 / d0 < 0.99)) ++prose_false;
    }
    if (json_n > 0) {
        std::printf("C1_JSON_MEAN (n=%d): MTP %.1f -> %.1f (%.2fx) | DF2 %.1f -> %.1f (%.2fx) | prose_regressions=%d\n",
                    json_n, json_mtp_off / json_n, json_mtp_on / json_n, json_mtp_on / json_mtp_off,
                    json_df2_off / json_n, json_df2_on / json_n, json_df2_on / json_df2_off, prose_false);
        check(json_mtp_on / json_mtp_off >= 1.45, "production SuffixDrafter+DraftPolicy C1 JSON MTP speedup >= 1.45x");
        check(json_df2_on / json_df2_off >= 1.35, "production SuffixDrafter+DraftPolicy C1 JSON DF2 speedup >= 1.35x");
        check(prose_false == 0, "production SuffixDrafter+DraftPolicy prose regressions == 0");
    }
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--replay-suite") == 0) {
        return run_replay_suite(argv[2]);
    }
    std::printf("draft_copy_test\n");
    test_flags_and_contracts();
    test_default_off_invariance_and_prose_guard();
    test_positive_controls();
    test_adversarial_and_isolation();
    test_json_v2();
    std::printf("draft_copy_test: %s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
