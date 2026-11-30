// src/ling32/ling32_main.cpp - strata-ling32: the Ling-3.2-Air (.strata v1.1) runner.
//
//   strata-ling32 --info FILE.strata                     config, layer kinds, sections, tensor counts
//   strata-ling32 --selfcheck FILE.strata                Section 5 golden vectors (codecs + FWHT-128), the start-up check
//   strata-ling32 --export-tokenizer FILE.strata DIR     DIR/tokenizer.hf.json, DIR/chat_template.jinja, DIR/ling32_tokens.json
//                                                        (text <-> ids is the Python side's job, as for Hy4: terminal/tools/ling32_tokenizer.py)
#include "strata/ling32/ling32_file.hpp"
#include "strata/ling32/ling32_selfcheck.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

using namespace strata::ling32;

namespace {

bool write_text(const std::filesystem::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
    return static_cast<bool>(f);
}

int cmd_info(const std::string& file) {
    Ling32File f;
    std::string err;
    if (!f.open(file, err, false)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
    const Cfg& c = f.cfg();
    int mla = 0;
    for (int il = 0; il < c.n_layers; ++il) mla += c.is_mla(il);
    std::printf("Ling-3.2-Air  %s\n", file.c_str());
    std::printf("  layers %d (%d KDA + %d MLA), %d dense + %d MoE, hidden %d, vocab %d, heads %d x %d\n", c.n_layers, c.n_layers - mla, mla, c.first_k_dense, c.n_moe(), c.D, c.V, c.H, c.hd);
    std::printf("  MoE: %d experts, top-%d of %d groups x %d, inter %d, shared %d, scale %.2f; MLA: kv_lora %d nope %d rope %d v %d theta %.0f\n", c.n_exp, c.top_k, c.n_group, c.n_exp / c.n_group,
                c.I_moe, c.I_shared, c.routed_scale, c.kv_lora, c.nope, c.rope, c.vhead, c.rope_theta);
    for (int i = 0; i < 6; ++i) {
        const auto& s = f.reader().header().sections[i];
        std::printf("  section %d: offset %llu, %llu B\n", i, static_cast<unsigned long long>(s.file_offset), static_cast<unsigned long long>(s.byte_length));
    }
    std::printf("  trunk tensors %zu, Section 2 tensors %zu, expert slabs %zu\n", f.man().trunk.size(), f.man().sec2.size(), f.reader().expert_directory().size());
    std::string derr;
    std::printf("  Section 3 directory vs manifest: %s\n", f.validate_directory(derr) ? "ok" : derr.c_str());
    return 0;
}

int cmd_selfcheck(const std::string& file) {
    Ling32File f;
    std::string err;
    if (!f.open(file, err, false)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
    const SelfcheckResult r = verify_section5_selfcheck(f);
    for (const auto& rec : r.records)
        std::printf("  S%d_K: %zu weights, fp16 mismatches %zu, dot err %.2e, fwht dot err %.2e  (Q8_1 activation path %.2e / %.2e)\n", rec.code_id, rec.n, rec.dec_mismatch, rec.err_dot,
                    rec.err_dot_fwht, rec.err_q8_dot, rec.err_q8_fwht);
    std::printf("Section 5 self-check: %s (max relative error %.2e)%s%s\n", r.ok ? "PASS" : "FAIL", r.max_rel_err, r.error.empty() ? "" : ": ", r.error.c_str());
    return r.ok ? 0 : 1;
}

int cmd_export_tokenizer(const std::string& file, const std::string& dir) {
    Ling32File f;
    std::string err;
    if (!f.open(file, err, true)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path d(dir);
    if (f.man().tokenizer_json.empty() || f.man().chat_template.empty()) {
        std::fprintf(stderr, "strata-ling32: this file's Section 0 has no tokenizer_json / chat_template\n");
        return 1;
    }
    char tok[256];
    std::snprintf(tok, sizeof tok, "{\"eos\":[%d,156892],\"pad\":%d,\"sampling\":{\"temperature\":0.6,\"top_p\":0.95,\"top_k\":20,\"repetition_penalty\":1.0}}\n", f.cfg().eos_id, f.cfg().pad_id);
    if (!write_text(d / "tokenizer.hf.json", f.man().tokenizer_json) || !write_text(d / "chat_template.jinja", f.man().chat_template) || !write_text(d / "ling32_tokens.json", tok)) {
        std::fprintf(stderr, "strata-ling32: cannot write into %s\n", dir.c_str());
        return 1;
    }
    std::printf("tokenizer: %zu bytes, chat template: %zu bytes\n", f.man().tokenizer_json.size(), f.man().chat_template.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && !std::strcmp(argv[1], "--info")) return cmd_info(argv[2]);
    if (argc >= 3 && !std::strcmp(argv[1], "--selfcheck")) return cmd_selfcheck(argv[2]);
    if (argc >= 4 && !std::strcmp(argv[1], "--export-tokenizer")) return cmd_export_tokenizer(argv[2], argv[3]);
    std::fprintf(stderr, "usage: strata-ling32 --info FILE | --selfcheck FILE | --export-tokenizer FILE DIR\n");
    return 2;
}
