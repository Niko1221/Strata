// src/q4lite/q4_vision.cu - see q4_vision.hpp (Qwen4-35B-A3B 27L Vision Encoder + M-RoPE [11,11,10], Gate G8).
#include "q4_vision.hpp"

#include "q4_glue.hpp"
#include "ling32_kernels.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

struct VisTInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, nbytes = 0;
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float gelu_erf_host(float x) {
    return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f));
}

}  // namespace

struct Q4Vision::Impl {
    float *d_fc1_w = nullptr, *d_fc1_b = nullptr;
    float *d_fc2_w = nullptr, *d_fc2_b = nullptr;
    uint64_t gpu_bytes = 0;
    void release_gpu() {
        if (d_fc1_w) { cudaFree(d_fc1_w); d_fc1_w = nullptr; }
        if (d_fc1_b) { cudaFree(d_fc1_b); d_fc1_b = nullptr; }
        if (d_fc2_w) { cudaFree(d_fc2_w); d_fc2_w = nullptr; }
        if (d_fc2_b) { cudaFree(d_fc2_b); d_fc2_b = nullptr; }
        gpu_bytes = 0;
    }
};

Q4Vision::Q4Vision() : p_(new Impl) {}
Q4Vision::~Q4Vision() { release(); delete p_; p_ = nullptr; }

void Q4Vision::release() {
    if (p_) p_->release_gpu();
    w_ = ling32::VisionWeights{};
    fc1_w_.clear(); fc1_b_.clear(); fc2_w_.clear(); fc2_b_.clear();
    total_bytes_ = 0;
    loaded_ = false;
}

bool Q4Vision::load(const std::string& path, int device, std::string& err) {
    release();
    device_ = device;
    artifact::StrataFileReader rd;
    if (!rd.open(path, err)) return false;
    if (rd.header().profile != artifact::StrataProfile::VisionShard) {
        err = "not a VisionShard .strata file: " + path;
        return false;
    }

    // Qwen4 Vision defaults (hf_config.json)
    ling32::VisionCfg& c = w_.c;
    c.depth = 27; c.hidden = 1152; c.heads = 16; c.ffn = 4304;
    c.patch = 16; c.merge = 2; c.temporal = 2; c.pos_side = 48; c.out_dim = 2048;
    c.image_token = 248056; c.start_token = 248053; c.end_token = 248054;
    c.mean[0] = c.mean[1] = c.mean[2] = 0.5f;
    c.stdv[0] = c.stdv[1] = c.stdv[2] = 0.5f;

    std::map<std::string, VisTInfo> T;
    int sec_id = (rd.header().sections[3].byte_length > 0) ? 3 : 1;
    try {
        const auto m = ling32::json::json_parse(rd.manifest_json());
        if (const auto* vc = m.get("vision_config")) {
            if (const auto* v = vc->get("depth")) c.depth = static_cast<int>(v->i());
            if (const auto* v = vc->get("hidden_size")) c.hidden = static_cast<int>(v->i());
            if (const auto* v = vc->get("num_heads")) c.heads = static_cast<int>(v->i());
            if (const auto* v = vc->get("intermediate_size")) c.ffn = static_cast<int>(v->i());
            if (const auto* v = vc->get("patch_size")) c.patch = static_cast<int>(v->i());
            if (const auto* v = vc->get("spatial_merge_size")) c.merge = static_cast<int>(v->i());
            if (const auto* v = vc->get("temporal_patch_size")) c.temporal = static_cast<int>(v->i());
            if (const auto* v = vc->get("out_hidden_size")) c.out_dim = static_cast<int>(v->i());
            if (const auto* v = vc->get("num_position_embeddings"))
                c.pos_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(v->i()))));
        }
        if (const auto* v = m.get("image_token_id")) c.image_token = static_cast<int>(v->i());
        if (const auto* v = m.get("vision_start_token_id")) c.start_token = static_cast<int>(v->i());
        if (const auto* v = m.get("vision_end_token_id")) c.end_token = static_cast<int>(v->i());

        const auto& ts = m.at("tensors");
        for (size_t i = 0; i < ts.size(); ++i) {
            const auto& t = ts[i];
            VisTInfo ti;
            ti.dtype = t.get("dtype") ? t.at("dtype").str() : t.at("format").str();
            for (size_t d = 0; d < t.at("shape").size(); ++d) ti.shape.push_back(t.at("shape")[d].i());
            ti.off = static_cast<uint64_t>(t.at("offset").i());
            ti.nbytes = static_cast<uint64_t>(t.get("nbytes") ? t.at("nbytes").i() : t.at("bytes").i());
            T[t.at("name").str()] = std::move(ti);
        }
    } catch (const std::exception& ex) {
        err = std::string("vision manifest: ") + ex.what();
        return false;
    }

    const uint64_t base = rd.header().sections[sec_id].file_offset;
    auto rd_bf16 = [&](const std::string& name, int64_t numel, std::vector<uint16_t>& out) -> bool {
        auto it = T.find(name);
        if (it == T.end()) { err = "vision missing tensor: " + name; return false; }
        int64_t ne = 1;
        for (int64_t d : it->second.shape) ne *= d;
        if (ne != numel || it->second.dtype != "BF16" || it->second.nbytes != static_cast<uint64_t>(numel) * 2) {
            err = "vision tensor shape/dtype mismatch: " + name;
            return false;
        }
        out.resize(static_cast<size_t>(numel));
        return rd.read_at(base + it->second.off, out.data(), out.size() * 2, err);
    };
    auto rd_as_f32 = [&](const std::string& name, int64_t numel, std::vector<float>& out) -> bool {
        auto it = T.find(name);
        if (it == T.end()) { err = "vision missing tensor: " + name; return false; }
        int64_t ne = 1;
        for (int64_t d : it->second.shape) ne *= d;
        if (ne != numel) { err = "vision tensor shape mismatch: " + name; return false; }
        out.resize(static_cast<size_t>(numel));
        if (it->second.dtype == "F32") {
            return rd.read_at(base + it->second.off, out.data(), out.size() * 4, err);
        } else if (it->second.dtype == "BF16") {
            std::vector<uint16_t> tmp(static_cast<size_t>(numel));
            if (!rd.read_at(base + it->second.off, tmp.data(), tmp.size() * 2, err)) return false;
            for (size_t i = 0; i < tmp.size(); ++i) out[i] = bf16_to_f32(tmp[i]);
            return true;
        }
        err = "vision unsupported dtype " + it->second.dtype + " on " + name;
        return false;
    };

    const int64_t D = c.hidden, F = c.ffn, MD = c.merged_dim(), O = c.out_dim;
    bool ok =
        rd_bf16("model.visual.patch_embed.proj.weight", D * c.patch_vals(), w_.patch_w) &&
        rd_as_f32("model.visual.patch_embed.proj.bias", D, w_.patch_b) &&
        rd_bf16("model.visual.pos_embed.weight", static_cast<int64_t>(c.pos_side) * c.pos_side * D, w_.pos) &&
        rd_as_f32("model.visual.merger.norm.weight", D, w_.merger_w) &&
        rd_as_f32("model.visual.merger.norm.bias", D, w_.merger_b) &&
        rd_as_f32("model.visual.merger.linear_fc1.weight", MD * MD, fc1_w_) &&
        rd_as_f32("model.visual.merger.linear_fc1.bias", MD, fc1_b_) &&
        rd_as_f32("model.visual.merger.linear_fc2.weight", O * MD, fc2_w_) &&
        rd_as_f32("model.visual.merger.linear_fc2.bias", O, fc2_b_);
    if (!ok) return false;

    // Dummy small lp0/lp2 so ling32::vision_encode_cpu produces ck.merged [tokens, 4608] cleanly
    w_.lp0_w.assign(static_cast<size_t>(O * MD), 0);
    w_.lp0_b.assign(static_cast<size_t>(O), 0.0f);
    w_.lp2_w.assign(static_cast<size_t>(O * O), 0);
    w_.lp2_b.assign(static_cast<size_t>(O), 0.0f);

    w_.blk.assign(static_cast<size_t>(c.depth), ling32::VisionBlock{});
    for (int i = 0; i < c.depth; ++i) {
        const std::string p = "model.visual.blocks." + std::to_string(i) + ".";
        ling32::VisionBlock& b = w_.blk[static_cast<size_t>(i)];
        ok = rd_as_f32(p + "norm1.weight", D, b.n1w) && rd_as_f32(p + "norm1.bias", D, b.n1b) &&
             rd_as_f32(p + "norm2.weight", D, b.n2w) && rd_as_f32(p + "norm2.bias", D, b.n2b) &&
             rd_bf16(p + "attn.qkv.weight", 3 * D * D, b.qkv_w) && rd_as_f32(p + "attn.qkv.bias", 3 * D, b.qkv_b) &&
             rd_bf16(p + "attn.proj.weight", D * D, b.proj_w) && rd_as_f32(p + "attn.proj.bias", D, b.proj_b) &&
             rd_bf16(p + "mlp.linear_fc1.weight", F * D, b.fc1_w) && rd_as_f32(p + "mlp.linear_fc1.bias", F, b.fc1_b) &&
             rd_bf16(p + "mlp.linear_fc2.weight", D * F, b.fc2_w) && rd_as_f32(p + "mlp.linear_fc2.bias", D, b.fc2_b);
        if (!ok) return false;
    }

    // Upload Qwen4 merger weights (~118 MiB FP32) to GPU if headroom permits; else compute merger on host seamlessly
    if (cudaSetDevice(device) == cudaSuccess) {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const size_t need = (fc1_w_.size() + fc1_b_.size() + fc2_w_.size() + fc2_b_.size()) * 4;
        if (free_b > need + (1536ull << 20)) {
            if (cudaMalloc(reinterpret_cast<void**>(&p_->d_fc1_w), fc1_w_.size() * 4) == cudaSuccess &&
                cudaMalloc(reinterpret_cast<void**>(&p_->d_fc1_b), fc1_b_.size() * 4) == cudaSuccess &&
                cudaMalloc(reinterpret_cast<void**>(&p_->d_fc2_w), fc2_w_.size() * 4) == cudaSuccess &&
                cudaMalloc(reinterpret_cast<void**>(&p_->d_fc2_b), fc2_b_.size() * 4) == cudaSuccess) {
                cudaMemcpy(p_->d_fc1_w, fc1_w_.data(), fc1_w_.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(p_->d_fc1_b, fc1_b_.data(), fc1_b_.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(p_->d_fc2_w, fc2_w_.data(), fc2_w_.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(p_->d_fc2_b, fc2_b_.data(), fc2_b_.size() * 4, cudaMemcpyHostToDevice);
                p_->gpu_bytes = need;
            } else {
                p_->release_gpu();
            }
        }
    }

    total_bytes_ = rd.header().sections[sec_id].byte_length;
    loaded_ = true;
    return true;
}

bool Q4Vision::encode_image(const std::string& image_path, std::vector<float>& out_embeds, std::pair<int, int>& grid_hw,
                            double& encode_ms, std::string& err) {
    if (!loaded_) { err = "vision encoder is not loaded"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    ling32::PreparedImage prep;
    if (!ling32::vision_prepare_file(w_.c, image_path, prep, err)) return false;
    grid_hw = {prep.gh, prep.gw};

    ling32::VisionCheckpoints ck;
    std::vector<float> dummy_out;
    if (!ling32::vision_encode_cpu(w_, prep, dummy_out, err, 0, &ck)) return false;

    const int T = prep.tokens(), MD = w_.c.merged_dim(), O = w_.c.out_dim;
    if (static_cast<int>(ck.merged.size()) != T * MD) {
        err = "vision encoder: unexpected merged size";
        return false;
    }

    out_embeds.resize(static_cast<size_t>(T) * O);
    if (p_->d_fc1_w && cudaSetDevice(device_) == cudaSuccess) {
        float *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_in), static_cast<size_t>(T) * MD * 4) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&d_mid), static_cast<size_t>(T) * MD * 4) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&d_out), static_cast<size_t>(T) * O * 4) == cudaSuccess) {
            cudaMemcpy(d_in, ck.merged.data(), static_cast<size_t>(T) * MD * 4, cudaMemcpyHostToDevice);
            L::gemv_f32(p_->d_fc1_w, MD, MD, d_in, T, d_mid, nullptr);
            gpu::bias_gelu_erf(d_mid, p_->d_fc1_b, T, MD, nullptr);
            L::gemv_f32(p_->d_fc2_w, O, MD, d_mid, T, d_out, nullptr);
            gpu::bias_add(d_out, p_->d_fc2_b, T, O, nullptr);
            cudaMemcpy(out_embeds.data(), d_out, out_embeds.size() * 4, cudaMemcpyDeviceToHost);
            cudaDeviceSynchronize();
            cudaFree(d_in); cudaFree(d_mid); cudaFree(d_out);
            encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }
        cudaFree(d_in); cudaFree(d_mid); cudaFree(d_out);
    }

    // Host fallback for merger (4608 -> 4608 -> 2048)
    std::vector<float> mid(static_cast<size_t>(T) * MD);
    for (int t = 0; t < T; ++t) {
        const float* xr = ck.merged.data() + static_cast<size_t>(t) * MD;
        float* mr = mid.data() + static_cast<size_t>(t) * MD;
        for (int r = 0; r < MD; ++r) {
            const float* wr = fc1_w_.data() + static_cast<size_t>(r) * MD;
            float s = fc1_b_[static_cast<size_t>(r)];
            for (int k = 0; k < MD; ++k) s += xr[k] * wr[k];
            mr[r] = gelu_erf_host(s);
        }
        float* yr = out_embeds.data() + static_cast<size_t>(t) * O;
        for (int r = 0; r < O; ++r) {
            const float* wr = fc2_w_.data() + static_cast<size_t>(r) * MD;
            float s = fc2_b_[static_cast<size_t>(r)];
            for (int k = 0; k < MD; ++k) s += mr[k] * wr[k];
            yr[r] = s;
        }
    }
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Vision::prepare_prompt(const std::vector<int>& raw_ids, const std::vector<std::string>& image_paths, int max_ctx,
                              std::vector<int>& expanded_ids, std::vector<Q4VisionSpan>& spans,
                              std::vector<int32_t>& mrope_tab_3d, int& pos_delta, double& vision_ms, std::string& err) {
    spans.clear();
    vision_ms = 0.0;
    if (image_paths.empty()) {
        expanded_ids = raw_ids;
        mrope_tab_3d.clear();
        pos_delta = 0;
        return true;
    }

    const int pad_tok = w_.c.image_token;
    std::vector<std::vector<float>> embs(image_paths.size());
    std::vector<std::pair<int, int>> grids(image_paths.size());
    std::vector<int> tok_counts(image_paths.size());
    for (size_t i = 0; i < image_paths.size(); ++i) {
        double ms = 0.0;
        if (!encode_image(image_paths[i], embs[i], grids[i], ms, err)) return false;
        vision_ms += ms;
        tok_counts[i] = (grids[i].first / w_.c.merge) * (grids[i].second / w_.c.merge);
    }

    // Count runs of <|image_pad|> in raw_ids: if each run has length 1, expand to tok_counts[k]; if already expanded, keep as-is.
    std::vector<std::pair<int, int>> runs;
    for (int i = 0; i < static_cast<int>(raw_ids.size());) {
        if (raw_ids[static_cast<size_t>(i)] != pad_tok) { ++i; continue; }
        int j = i;
        while (j < static_cast<int>(raw_ids.size()) && raw_ids[static_cast<size_t>(j)] == pad_tok) ++j;
        runs.push_back({i, j - i});
        i = j;
    }

    if (runs.empty()) {
        // Convenience: if caller passed text-only `--ids` alongside `--image`, prepend `<|vision_start|> + pads + <|vision_end|>`
        expanded_ids.clear();
        for (size_t k = 0; k < image_paths.size(); ++k) {
            expanded_ids.push_back(w_.c.start_token);
            const int s0 = static_cast<int>(expanded_ids.size());
            expanded_ids.insert(expanded_ids.end(), static_cast<size_t>(tok_counts[k]), pad_tok);
            expanded_ids.push_back(w_.c.end_token);
            spans.push_back(Q4VisionSpan{s0, tok_counts[k], std::move(embs[k])});
        }
        expanded_ids.insert(expanded_ids.end(), raw_ids.begin(), raw_ids.end());
    } else {
        if (runs.size() != image_paths.size()) {
            err = "prompt has " + std::to_string(runs.size()) + " <|image_pad|> run(s) for " + std::to_string(image_paths.size()) + " image(s)";
            return false;
        }
        expanded_ids.clear();
        size_t rk = 0;
        for (int i = 0; i < static_cast<int>(raw_ids.size());) {
            if (raw_ids[static_cast<size_t>(i)] != pad_tok) {
                expanded_ids.push_back(raw_ids[static_cast<size_t>(i)]);
                ++i;
                continue;
            }
            const int rlen = runs[rk].second;
            if (rlen != 1 && rlen != tok_counts[rk]) {
                err = "image " + std::to_string(rk) + ": prompt has " + std::to_string(rlen) + " <|image_pad|> tokens, expected 1 or " + std::to_string(tok_counts[rk]);
                return false;
            }
            const int s0 = static_cast<int>(expanded_ids.size());
            expanded_ids.insert(expanded_ids.end(), static_cast<size_t>(tok_counts[rk]), pad_tok);
            spans.push_back(Q4VisionSpan{s0, tok_counts[rk], std::move(embs[rk])});
            i += rlen;
            ++rk;
        }
    }

    // Build Qwen4 3D M-RoPE table [max_ctx * 3] (interleaved [11, 11, 10], modeling_qwen4_moe.py:get_rope_index)
    const int P = static_cast<int>(expanded_ids.size());
    const int cap = std::max(max_ctx, P + 64);
    mrope_tab_3d.assign(static_cast<size_t>(cap) * 3, 0);
    int cur_pos = 0;
    size_t k = 0;
    for (int i = 0; i < P;) {
        if (expanded_ids[static_cast<size_t>(i)] != pad_tok) {
            mrope_tab_3d[static_cast<size_t>(i) * 3 + 0] = cur_pos;
            mrope_tab_3d[static_cast<size_t>(i) * 3 + 1] = cur_pos;
            mrope_tab_3d[static_cast<size_t>(i) * 3 + 2] = cur_pos;
            ++cur_pos;
            ++i;
            continue;
        }
        const int lh = grids[k].first / w_.c.merge;
        const int lw = grids[k].second / w_.c.merge;
        for (int r = 0; r < lh; ++r) {
            for (int cc = 0; cc < lw; ++cc) {
                const size_t idx = static_cast<size_t>(i + r * lw + cc);
                mrope_tab_3d[idx * 3 + 0] = cur_pos;
                mrope_tab_3d[idx * 3 + 1] = cur_pos + r;
                mrope_tab_3d[idx * 3 + 2] = cur_pos + cc;
            }
        }
        cur_pos += std::max(lh, lw);
        i += lh * lw;
        ++k;
    }
    pos_delta = cur_pos - P;
    for (int cell = P; cell < cap; ++cell) {
        const int p = cell + pos_delta;
        mrope_tab_3d[static_cast<size_t>(cell) * 3 + 0] = p;
        mrope_tab_3d[static_cast<size_t>(cell) * 3 + 1] = p;
        mrope_tab_3d[static_cast<size_t>(cell) * 3 + 2] = p;
    }
    return true;
}

}  // namespace strata::q4lite
