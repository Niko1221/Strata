// src/mimo2/mimo2_load_test.cpp - the W1 milestone's gate (MIMO-PORT-PLAN.md): open a mimo2 GGUF (any shard of the
// 4-shard MXFP4 source, or the single IQ2_Mix build), check the architecture and the tensor inventory against the
// model's own metadata, dequantize a sample of every type present (the kvalues invariant for MXFP4, the scale and
// integral invariants for Q8_0, the finite-scale and offset-bracket invariants for the types the scalar lane does
// not decode), convert MXFP4 rows to BF16 and require bit equality with the reference, and print the layout plan.
//
//   mimo2_load_test <any shard .gguf> [--vram-gb N]
//
// Reads only: the shards are mmapped, and the pages touched are the headers plus a few sample tensors.
#include "mimo2_gguf.hpp"

#include "mimo2_graph.hpp"

#include "strata/artifact/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace mimo2 = strata::mimo2;
using namespace strata;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::string gb(uint64_t b) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f", (double) b / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

// ---- one block of a type dequantized (false: the scalar lane has no decoder for it)
bool dequant_block(uint32_t type, const uint8_t* blk, float* out) {
    switch (type) {
        case 0: std::memcpy(out, blk, 4); return true;
        case 1: out[0] = strata::fp16_to_fp32(strata::read_u16(blk)); return true;
        case 30: out[0] = strata::bf16_to_fp32(strata::read_u16(blk)); return true;
        case 8: strata::dequantize_q8_0(blk, out); return true;
        case 39: strata::dequantize_mxfp4(blk, out); return true;
        case 12: strata::dequantize_q4_K(blk, out); return true;
        case 14: strata::dequantize_q6_K(blk, out); return true;
        case 20: strata::dequantize_iq4_nl(blk, out); return true;
        case 23: strata::dequantize_iq4_xs(blk, out); return true;
        default: return false;   // the grid i-quants: the structural invariants below, not a scalar decode
    }
}

// The ggml half scale these types' blocks carry at `off` (0 for most; Q3_K and Q6_K keep it last).
bool fp16_scale_at(uint32_t type, int& off) {
    switch (type) {
        case 8: case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29:
        case 10: case 12: case 13:
            off = 0;
            return true;
        case 11: off = 108; return true;
        case 14: off = 208; return true;
        default: return false;
    }
}

// ---- the per-type sample: false when an invariant breaks (what says which)
bool sample_type(const strata::TensorInfo& t, const uint8_t* base, std::string& what) {
    const int bv = mimo2::type_block_values(t.type);
    if (t.shape.empty() || t.shape[0] % (uint64_t) bv != 0) {
        what = "row not whole blocks";
        return false;
    }
    const uint64_t nrows = t.elements() / t.shape[0];
    const size_t row_bytes = (size_t) (strata::tensor_payload_bytes(t) / nrows);
    const size_t blk_bytes = row_bytes / (size_t) (t.shape[0] / (uint64_t) bv);
    const int nb = (int) (t.shape[0] / (uint64_t) bv);
    const int rows = (int) std::min<uint64_t>(nrows, 4);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = base + (size_t) r * row_bytes;
        for (int b = 0; b < nb; b += std::max(1, nb / 4)) {
            const uint8_t* blk = row + (size_t) b * blk_bytes;
            float out[256];
            if (dequant_block(t.type, blk, out)) {
                for (int j = 0; j < bv; ++j)
                    if (!std::isfinite(out[j])) {
                        what = "non-finite value";
                        return false;
                    }
                if (t.type == 39) {
                    // the kvalues invariant: v / 2^(e-128) is one of the table's values, exactly (a power-of-two
                    // scale divides exactly), and the BF16 conversion is bit-equal.
                    const float d = strata::e8m0_to_fp32_half(blk[0]);
                    for (int j = 0; j < 32; ++j) {
                        const float v = out[j];
                        const float q = d != 0.0f ? v / d : 0.0f;
                        bool in = d == 0.0f;
                        for (int k = 0; in == false && k < 16; ++k) in = q == (float) strata::kvalues_mxfp4[k];
                        if (!in) {
                            what = "value outside the kvalues table";
                            return false;
                        }
                        if (strata::bf16_to_fp32(mimo2::bf16_rn(v)) != v) {
                            what = "bf16 conversion inexact";
                            return false;
                        }
                    }
                }
                if (t.type == 8) {
                    // the integral invariant: v = int8 * d with an fp16 d, so v/d is that exact integer.
                    const float d = strata::fp16_to_fp32(strata::read_u16(blk));
                    if (d != 0.0f)
                        for (int j = 0; j < 32; ++j) {
                            const float q = out[j] / d;
                            if (q != std::floor(q) || std::fabs(q) > 127.0f) {
                                what = "value not int8 * scale";
                                return false;
                            }
                        }
                }
            }
            // the half scale the layout carries (any type that has one): finite, or the bytes are misread
            int off = 0;
            if (fp16_scale_at(t.type, off)) {
                const float d = strata::fp16_to_fp32(strata::read_u16(blk + off));
                if (!std::isfinite(d)) {
                    what = "non-finite fp16 scale";
                    return false;
                }
            }
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: mimo2_load_test <any shard .gguf> [--vram-gb N]\n");
        return 2;
    }
    const std::string path = argv[1];
    uint64_t vram_gb = 64;   // 2 x 32GB: the pair of cards
    for (int i = 2; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--vram-gb") == 0) vram_gb = std::strtoull(argv[i + 1], nullptr, 10);

    // ---- open (every shard mapped, the split keys validated)
    std::printf("mimo2_load_test: %s\n", path.c_str());
    std::unique_ptr<strata::GgufModel> model;
    try {
        model.reset(new strata::GgufModel(strata::gguf_split_paths(path)));
    } catch (const std::exception& e) {
        std::printf("  open: %s\n  FAIL\n", e.what());
        return 1;
    }
    const strata::GgufFile& meta = model->meta();
    check(model->size() >= 1, "model opens (shards: " + std::to_string(model->size()) + ")");

    // ---- the architecture and the inventory
    const MetaValue* arch = meta.get("general.architecture");
    check(arch && arch->type == MetaType::STRING && arch->s == "mimo2", "general.architecture == mimo2");
    size_t total = 0;
    for (size_t s = 0; s < model->size(); ++s) total += model->shard(s).tensors().size();
    check(total == 508, "tensor inventory == 508 across the shards (got " + std::to_string(total) + ")");
    const MetaValue* split_n = meta.get("split.tensors.count");
    if (split_n) check(split_n->u == total, "split.tensors.count agrees (" + std::to_string(split_n->u) + ")");

    // ---- the geometry from the metadata
    strata::mimo2::Geometry g;
    const std::string gerr = strata::mimo2::read_geometry(meta, g);
    check(gerr.empty(), "geometry reads: " + (gerr.empty() ? std::string("ok") : gerr));
    if (gerr.empty()) {
        check(g.n_layer == 48 && g.n_nextn == 3 && g.n_layer_all == 51, "51 blocks = 48 trunk + 3 MTP");
        check(g.n_embd == 4096, "n_embd == 4096");
        check(g.n_vocab == 152576, "n_vocab == 152576");
        check(g.n_head == 64 && g.head_dim_k == 192 && g.head_dim_v == 128, "64 heads, d_k 192, d_v 128");
        check(g.n_expert == 256 && g.n_expert_used == 8 && g.n_ff_exp == 2048, "256 experts, top-8, n_ff 2048");
        check(g.n_ff == 16384, "dense n_ff == 16384");
        check(g.n_swa == 128, "sliding window 128");
        check(g.rope_dims == 64, "partial RoPE: 64 of 192 dims");
        check(std::fabs(g.value_scale - 0.707) < 1e-3, "value_scale == 0.707");
        check(std::fabs(g.rms_eps - 1e-6) < 1e-12, "rms eps 1e-6");
        // the layer pattern: full attention (kv 4) at 0,5,11,...,47; SWA (kv 8) elsewhere
        std::vector<int> full;
        for (int64_t l = 0; l < g.n_layer_all; ++l)
            if (g.kv_heads[(size_t) l] == 4) full.push_back((int) l);
        const int want_full[] = {0, 5, 11, 17, 23, 29, 35, 41, 47};
        bool same = (int) full.size() == (int) (sizeof want_full / sizeof want_full[0]);
        for (size_t i = 0; same && i < full.size(); ++i) same = full[i] == want_full[i];
        check(same, "full-attention layers (kv=4): 0,5,11,17,23,29,35,41,47");
        check((int64_t) g.swa_pattern.size() == g.n_layer_all, "swa pattern per layer");
    }

    // ---- the per-layer shape contracts (the fused qkv, the expert blocks, the dense FFN)
    {
        bool qkv_ok = true, out_ok = true, exp_ok = true, dense_ok = true, meta_ok = true;
        for (int64_t l = 0; l < g.n_layer_all; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const auto expect = [&](const char* name, std::vector<uint64_t> ne, bool& ok) {
                const TensorInfo* t = model->find(p + name);
                if (!t || t->shape != ne) ok = false;
            };
            expect("attn_qkv.weight", {(uint64_t) g.n_embd, (uint64_t) g.qkv_width(l)}, qkv_ok);
            expect("attn_output.weight", {(uint64_t) (g.n_head * g.head_dim_v), (uint64_t) g.n_embd}, out_ok);
            expect("attn_norm.weight", {(uint64_t) g.n_embd}, meta_ok);
            expect("ffn_norm.weight", {(uint64_t) g.n_embd}, meta_ok);
            if (l >= 1 && l < g.n_layer) {   // the MoE layers: blk.1-47 (the MTP blocks run a dense FFN)
                expect("ffn_gate_exps.weight",
                       {(uint64_t) g.n_embd, (uint64_t) g.n_ff_exp, (uint64_t) g.n_expert}, exp_ok);
                expect("ffn_up_exps.weight",
                       {(uint64_t) g.n_embd, (uint64_t) g.n_ff_exp, (uint64_t) g.n_expert}, exp_ok);
                expect("ffn_down_exps.weight",
                       {(uint64_t) g.n_ff_exp, (uint64_t) g.n_embd, (uint64_t) g.n_expert}, exp_ok);
                expect("ffn_gate_inp.weight", {(uint64_t) g.n_embd, (uint64_t) g.n_expert}, exp_ok);
                expect("exp_probs_b.bias", {(uint64_t) g.n_expert}, exp_ok);
            }
            if (l == 0 || l >= g.n_layer) {
                expect("ffn_gate.weight", {(uint64_t) g.n_embd, (uint64_t) g.n_ff}, dense_ok);
                expect("ffn_up.weight", {(uint64_t) g.n_embd, (uint64_t) g.n_ff}, dense_ok);
                expect("ffn_down.weight", {(uint64_t) g.n_ff, (uint64_t) g.n_embd}, dense_ok);
            }
        }
        check(qkv_ok, "attn_qkv [4096, 64*192 + kv*(192+128)] every layer");
        check(out_ok, "attn_output [8192, 4096] every layer");
        check(exp_ok, "expert blocks [4096|2048, 2048|4096, 256] on the MoE layers");
        check(dense_ok, "dense FFN [4096,16384]/[16384,4096] on blk.0 and the MTP blocks");
        check(meta_ok, "norms [4096] every layer");
        const TensorInfo* te = model->find("token_embd.weight");
        const TensorInfo* ow = model->find("output.weight");
        check(te && te->shape == std::vector<uint64_t>{(uint64_t) g.n_embd, (uint64_t) g.n_vocab},
              "token_embd [4096, 152576]");
        check(ow && ow->shape == std::vector<uint64_t>{(uint64_t) g.n_embd, (uint64_t) g.n_vocab},
              "output [4096, 152576]");
    }

    // ---- the layout invariants: every tensor's payload inside its file, no overlaps (the ggml block geometry
    // against the shards' own offset brackets - the Q2_0 artifact's trick, on every type)
    {
        size_t bad = 0, unknown = 0;
        std::string first_bad;
        for (size_t s = 0; s < model->size(); ++s) {
            const strata::GgufFile& f = model->shard(s);
            uint64_t prev_end = 0;
            bool first = true;
            for (const auto& t : f.tensors()) {
                const uint64_t bytes = strata::tensor_payload_bytes(t);
                if (bytes == 0) {
                    ++unknown;
                    if (first_bad.empty()) first_bad = t.name;
                    continue;
                }
                if (!model->in_bounds(t, s) || (!first && t.offset < prev_end)) {
                    ++bad;
                    if (first_bad.empty()) first_bad = t.name;
                }
                prev_end = t.offset + bytes;
                first = false;
            }
        }
        check(unknown == 0, "every tensor's type has a known block layout" +
                                (unknown ? " (first unknown: " + first_bad + ")" : std::string()));
        check(bad == 0, "payloads inside their files, no overlaps" +
                                (bad ? " (first: " + first_bad + ")" : std::string()));
    }

    // ---- the dequant sample: one tensor per type present (the metadata shard's first), plus the MXFP4 -> BF16
    // row conversion against the reference decode
    {
        std::vector<uint32_t> types;
        for (const auto& t : model->shard(0).tensors()) {
            if (std::find(types.begin(), types.end(), t.type) == types.end()) types.push_back(t.type);
        }
        check(!types.empty(), "types present: " + std::to_string(types.size()));
        for (uint32_t ty : types) {
            for (const auto& q : model->shard(0).tensors()) {
                if (q.type != ty) continue;
                std::string what;
                const bool ok = sample_type(q, model->shard(0).tensor_data(q), what);
                check(ok, std::string("sample ") + mimo2::type_name(ty) + " (" + q.name + ")" +
                              (ok ? std::string() : ": " + what));
                break;
            }
        }
        // the MXFP4 -> BF16 row conversion: bit equality with the reference, on the first expert tensor
        const TensorInfo* mx = model->find("blk.1.ffn_gate_exps.weight");
        if (mx && mx->type == 39) {
            const uint8_t* base = model->shard(0).tensor_data(*mx);
            const uint64_t nrows = mx->elements() / mx->shape[0];
            const size_t rb = (size_t) (strata::tensor_payload_bytes(*mx) / nrows);
            std::vector<uint16_t> dst((size_t) mx->shape[0]);
            mimo2::mxfp4_rows_to_bf16(base, rb, 1, (int) mx->shape[0], dst.data());
            bool bits_ok = true;
            size_t at = 0;
            for (uint64_t b = 0; bits_ok && b < mx->shape[0] / 32; ++b) {
                float ref[32];
                strata::dequantize_mxfp4(base + b * 17, ref);
                for (int j = 0; j < 32; ++j, ++at)
                    if (strata::bf16_to_fp32(dst[at]) != ref[j]) bits_ok = false;
            }
            check(bits_ok, "mxfp4_rows_to_bf16 bit-equal to the reference (a whole expert row)");
        } else {
            std::printf("  (no MXFP4 expert tensor in shard 1: the BF16 conversion sample skipped)\n");
        }
    }

    // ---- the layout plan
    {
        // the W2 graph's configuration read (the geometry plus the metadata keys the graph consumes: the rope
        // bases, the gating func; the per-layer sinks/MoE presence from the tensors)
        std::string cfg_err;
        const strata::mimo2::GraphCfg gc = strata::mimo2::GraphCfg::from(g, *model, 128, cfg_err);
        check(cfg_err.empty(), "graph cfg reads: " + (cfg_err.empty() ? std::string("ok") : cfg_err));
        if (cfg_err.empty()) {
            check(gc.n_layer == g.n_layer && (int) gc.layers.size() == (int) g.n_layer,
                  "graph cfg: every trunk layer configured");
            int64_t swa = 0, sink = 0, moe = 0;
            for (const auto& lc : gc.layers) {
                swa += lc.swa;
                sink += lc.sinks;
                moe += lc.moe;
            }
            std::printf("  graph cfg: %lld SWA layers, %lld with sinks, %lld MoE layers, chunk %d, "
                        "freq_base %.3g / swa %.3g\n",
                        (long long) swa, (long long) sink, (long long) moe, gc.chunk, gc.freq_base,
                        gc.freq_base_swa);
            check(moe == 47 && sink == 39, "graph cfg: 47 MoE layers, 39 sink layers (the trunk's SWA ones; "
                                           "the MTP blocks' own sinks are not trunk layers)");
        }

        const strata::mimo2::Plan plan =
            strata::mimo2::plan_layout(*model, g, vram_gb * 1024ULL * 1024ULL * 1024ULL);
        check(plan.error.empty(), "plan: " + (plan.error.empty() ? std::string("every tensor placed") : plan.error));
        struct Row {
            std::string group, type;
            int n = 0;
            uint64_t bytes = 0;
            int dev = 0, cpu = 0, conv = 0;
        };
        std::vector<Row> rows;
        auto group_of = [](const strata::mimo2::PlanEntry& e) {
            switch (e.role) {
                case strata::mimo2::Role::Embd: return "token_embd";
                case strata::mimo2::Role::Output: return "output";
                case strata::mimo2::Role::OutputNorm: return "output_norm";
                case strata::mimo2::Role::AttnQkv: return "attn.qkv";
                case strata::mimo2::Role::AttnOut: return "attn.out";
                case strata::mimo2::Role::AttnNorm: return "attn.norm";
                case strata::mimo2::Role::AttnSinks: return "attn.sinks";
                case strata::mimo2::Role::FfnNorm: return "ffn.norm";
                case strata::mimo2::Role::Router: return "moe.router";
                case strata::mimo2::Role::ExpProbs: return "moe.exp_probs";
                case strata::mimo2::Role::Nextn: return "mtp.glue";
                case strata::mimo2::Role::FfnGate:
                case strata::mimo2::Role::FfnUp:
                case strata::mimo2::Role::FfnDown: return "dense.ffn";
                default: return "moe.experts";
            }
        };
        for (const auto& e : plan.rows) {
            Row r;
            r.group = e.layer >= 0 &&
                              (e.role == strata::mimo2::Role::ExpGate || e.role == strata::mimo2::Role::ExpUp ||
                               e.role == strata::mimo2::Role::ExpDown)
                          ? "experts blk." + std::to_string(e.layer)
                          : group_of(e);
            r.type = mimo2::type_name(e.type);
            bool merged = false;
            for (auto& x : rows)
                if (x.group == r.group && x.type == r.type) {
                    x.n++;
                    x.bytes += e.bytes;
                    x.dev += e.lane == strata::mimo2::Lane::Device;
                    x.cpu += e.lane == strata::mimo2::Lane::Cpu;
                    x.conv += e.lane == strata::mimo2::Lane::Convert;
                    merged = true;
                    break;
                }
            if (!merged) {
                r.n = 1;
                r.bytes = e.bytes;
                r.dev = e.lane == strata::mimo2::Lane::Device;
                r.cpu = e.lane == strata::mimo2::Lane::Cpu;
                r.conv = e.lane == strata::mimo2::Lane::Convert;
                rows.push_back(r);
            }
        }
        std::printf("\n  layout plan (budget %.0f GB, device %.2f GB / cpu %.2f GB):\n", (double) vram_gb,
                    (double) plan.device_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double) plan.cpu_bytes / (1024.0 * 1024.0 * 1024.0));
        std::printf("  %-22s %-8s %6s %9s  %s\n", "group", "type", "n", "GB", "lane");
        for (const auto& r : rows) {
            std::string lane = r.dev && (r.cpu || r.conv) ? "gpu+cpu" : r.dev ? "gpu" : r.conv ? "cpu(bf16)" : "cpu";
            std::printf("  %-22s %-8s %6d %9s  %s\n", r.group.c_str(), r.type.c_str(), r.n, gb(r.bytes).c_str(),
                        lane.c_str());
        }
        // the experts' per-layer placement, one compact line
        std::string line;
        int lane = -1, lo = -1, hi = -1;
        auto flush = [&]() {
            if (lo < 0) return;
            line += (line.size() ? " " : std::string()) + std::to_string(lo) +
                    (hi != lo ? "-" + std::to_string(hi) : std::string()) + (lane ? "G" : "C");
        };
        for (const auto& e : plan.rows) {
            if (e.role != strata::mimo2::Role::ExpGate) continue;
            const int l = e.lane == strata::mimo2::Lane::Device ? 1 : 0;
            if (lo >= 0 && (l != lane || e.layer != hi + 1)) flush();
            if (lo < 0 || l != lane || e.layer != hi + 1) {
                lane = l;
                lo = e.layer;
            }
            hi = e.layer;
        }
        flush();
        std::printf("\n  experts by layer (G on the cards, C the CPU lane): %s\n", line.c_str());
    }

    std::printf("\n%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
