// tests/core/pack_map_test.cpp - running a Qwen4 GGUF as downloaded (synthetic files: no model, no GPU).
//   1. GgufFile names the parts of llama.cpp's merged Qwen4 tensors: their rows, their offsets, the trunk's block count,
//      and the directory's own tensor count stays what the split keys count.
//   2. the same file with a shape its metadata does not say is refused.
//   3. PackFile: a plain file, and a map with every conversion, a gap, and reads that start and end inside a block.
//   4. a map whose model file changed size or is missing is refused, and names the file.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/pack_file.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
std::filesystem::path write(const char* name, const void* p, size_t n) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path, std::ios::binary).write((const char*) p, (std::streamsize) n);
    return path;
}
std::filesystem::path write(const char* name, const std::string& s) { return write(name, s.data(), s.size()); }

// inner 4, state 2, group 1: qkv 2*2*1 + 4 = 8 rows, gate 4 rows, beta and alpha 2 rows each; low rank 3, count 2
std::filesystem::path merged_gguf(uint64_t qkv_gate_rows) {
    struct T { std::string name; uint64_t ne0, ne1; };
    const std::vector<T> ts = {{"token_embd.weight", 4, 2}, {"blk.0.attn_qkv_gate.weight", 4, qkv_gate_rows},
                               {"blk.0.ssm_beta_alpha.weight", 4, 4}, {"blk.0.hc_attn_down_inject.weight", 4, 5},
                               {"blk.0.hc_ffn_down_inject.weight", 4, 5}, {"blk.1.attn_q.weight", 4, 1}};
    const std::vector<std::pair<std::string, uint32_t>> kv = {
        {"block_count", 2}, {"nextn_predict_layers", 1}, {"ssm.inner_size", 4}, {"ssm.state_size", 2}, {"ssm.group_count", 1},
        {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 3}};
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, kv.size() + 2);
    put_str(b, "general.architecture");
    put<uint32_t>(b, 8);
    put_str(b, "qwen4exp");
    for (const auto& [k, v] : kv) {
        put_str(b, "qwen4exp." + k);
        put<uint32_t>(b, 4);
        put<uint32_t>(b, v);
    }
    put_str(b, "qwen4exp.attention.compress_ratios");
    put<uint32_t>(b, 9);
    put<uint32_t>(b, 4);
    put<uint64_t>(b, 2);
    put<uint32_t>(b, 7);
    put<uint32_t>(b, 9);
    uint64_t at = 0;
    for (const auto& t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, 2);
        put<uint64_t>(b, t.ne0);
        put<uint64_t>(b, t.ne1);
        put<uint32_t>(b, 0);   // F32
        put<uint64_t>(b, at);
        at += (t.ne0 * t.ne1 * 4 + 31) / 32 * 32;
    }
    b.resize((b.size() + 31) / 32 * 32);
    for (uint64_t i = 0; i < at / 4; ++i) put<float>(b, (float) i);
    return write("strata_pack_map_test.gguf", b.data(), b.size());
}
}  // namespace

int main() {
    std::printf("pack_map_test\n");
    {
        const auto path = merged_gguf(12);
        try {
            strata::GgufFile g(path.string());
            // `name` has `rows` rows of 16 bytes; when `first` is given, it starts `first_rows` rows after it
            const auto part = [&](const char* name, uint64_t rows, const char* first = nullptr, uint64_t first_rows = 0) {
                const auto* t = g.find(name);
                const auto* a = first ? g.find(first) : nullptr;
                return t && t->shape.size() == 2 && t->shape[0] == 4 && t->shape[1] == rows &&
                       (!first || (a && t->offset == a->offset + first_rows * 16));
            };
            check(part("blk.0.attn_qkv.weight", 8) && part("blk.0.attn_gate.weight", 4, "blk.0.attn_qkv.weight", 8),
                  "attn_qkv_gate is attn_qkv, then attn_gate");
            check(part("blk.0.ssm_beta.weight", 2) && part("blk.0.ssm_alpha.weight", 2, "blk.0.ssm_beta.weight", 2),
                  "ssm_beta_alpha is ssm_beta, then ssm_alpha");
            check(part("blk.0.hc_attn_down.weight", 3) && part("blk.0.hc_attn_inject.weight", 2, "blk.0.hc_attn_down.weight", 3) &&
                      part("blk.0.hc_ffn_down.weight", 3) && part("blk.0.hc_ffn_inject.weight", 2, "blk.0.hc_ffn_down.weight", 3),
                  "hc_*_down_inject is down, then inject");
            const auto* gate = g.find("blk.0.attn_gate.weight");
            float v = 0;
            if (gate) std::memcpy(&v, g.tensor_data(*gate), 4);
            check(v == 8 + 8 * 4, "a part's bytes are its rows of the merged tensor");
            check(!g.find("blk.1.attn_q.weight") && !g.find("blk.0.attn_qkv_gate.weight") && g.tensors().size() == 9,
                  "the draft layer and the merged names are gone");
            const auto* bc = g.get("qwen4exp.block_count");
            const auto* cr = g.get("qwen4exp.attention.compress_ratios");
            check(bc && bc->u == 1 && !g.get("qwen4exp.nextn_predict_layers") && cr && cr->count == 1 && cr->items.size() == 1,
                  "the metadata counts the trunk");
            check(g.listed_tensors() == 6, "listed_tensors() is the directory's own count");
        } catch (const std::exception& e) {
            check(false, e.what());
        }
        std::filesystem::remove(path);
    }
    {
        const auto path = merged_gguf(11);
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.find("blk.0.attn_qkv_gate.weight") != std::string::npos, "a merged tensor of another shape is refused, by name");
    }
    {
        std::vector<uint8_t> src;
        for (int i = 0; i < 8; ++i) put<uint8_t>(src, (uint8_t) (i + 1));   // at 0: copied
        put<uint16_t>(src, 0x3C00);                                          // at 8: a Q8_0 block, scale 1.0
        for (int i = 0; i < 32; ++i) put<int8_t>(src, (int8_t) (i - 16));
        put<uint16_t>(src, 0);
        put<float>(src, 1.5f);                                               // at 44: F32
        put<float>(src, -2.0f);
        put<uint16_t>(src, 0x3F80);                                          // at 52: BF16 1.0
        const auto sp = write("strata pack map src.bin", src.data(), src.size());   // spaces, as in a user's folder
        std::vector<uint8_t> want;
        for (int i = 0; i < 8; ++i) put<uint8_t>(want, (uint8_t) (i + 1));
        put<uint64_t>(want, 0);                                              // a gap
        for (int i = 0; i < 32; ++i) {
            const float f = (float) (i - 16);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            put<uint16_t>(want, (uint16_t) (u >> 16));
        }
        put<uint16_t>(want, 0x3FC0);
        put<uint16_t>(want, 0xC000);
        put<uint16_t>(want, 0x3C00);
        put<uint16_t>(want, 0);                                              // the tail
        const auto body = [](size_t n) {
            return "strata pack map v1\nsize 88\nsrc " + std::to_string(n) + " strata pack map src.bin\n"
                   "seg 0 8 0 0 copy\nseg 16 64 0 8 q8_0-bf16\nseg 80 4 0 44 f32-bf16\nseg 84 2 0 52 bf16-f16\n";
        };
        const auto mp = write("strata_pack_map_test.map", body(src.size()));
        const auto pp = write("strata_pack_map_test.bin", want.data(), want.size());
        for (const auto& p : {mp, pp}) {
            std::string err;
            const auto f = strata::PackFile::open(p.string(), err);
            bool ok = f && f->size() == want.size();
            for (size_t o = 0; ok && o <= want.size(); ++o)
                for (size_t n = 0; ok && o + n <= want.size(); ++n) {
                    std::vector<uint8_t> got(n + 1, 0xAA);
                    ok = f->read_at(o, got.data(), n) && std::memcmp(got.data(), want.data() + o, n) == 0 && got[n] == 0xAA;
                }
            check(ok, p == mp ? "a map: every range gives the bytes it stands for" : "a plain file: every range gives its own bytes");
            char c;
            check(f && !f->read_at(want.size(), &c, 1), "  a read past the end is refused");
        }
        std::string err;
        write("strata_pack_map_test.map", body(src.size() + 1));
        check(!strata::PackFile::open(mp.string(), err) && err.find("strata pack map src.bin") != std::string::npos,
              "a model file of another size is refused, by name");
        write("strata_pack_map_test.map", body(src.size()));
        std::filesystem::remove(sp);
        check(!strata::PackFile::open(mp.string(), err) && err.find("missing") != std::string::npos, "a missing model file is refused");
        std::filesystem::remove(mp);
        std::filesystem::remove(pp);
    }
    std::printf(g_fail ? "pack_map_test: %d FAILED\n" : "pack_map_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
