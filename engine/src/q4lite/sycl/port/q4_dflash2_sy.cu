// src/q4lite/sycl/port/q4_dflash2_sy.cu - see q4_dflash2_sy.hpp
#include "q4_dflash2_sy.hpp"

#include "ling32_kernels.hpp"
#include "strata/kernels/dflash2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace strata::q4lite {

namespace K = strata::kernels;
namespace L = strata::ling32::gpu;

namespace {

inline void* qptr_of(cudaStream_t s) {
    return static_cast<void*>(&strata::sy::queue_of(s));
}

bool df2_finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97) {
        if (!std::isfinite(lg[i])) return false;
    }
    return true;
}

void df2_apply_penalties(float* lg, int V, const MtpSampleParams& sp, const std::vector<int>& seq, std::vector<int>& cnt_scratch) {
    if (!sp.has_penalty() || sp.pen_last_n == 0) return;
    const int n = static_cast<int>(seq.size());
    int lo = sp.pen_last_n < 0 ? 0 : std::max(0, n - sp.pen_last_n);
    if (sp.pen_from >= 0) lo = std::max(lo, std::min(sp.pen_from, n));
    cnt_scratch.clear();
    for (int i = lo; i < n; ++i) {
        if (seq[i] >= 0 && seq[i] < V) cnt_scratch.push_back(seq[i]);
    }
    std::sort(cnt_scratch.begin(), cnt_scratch.end());
    for (size_t a = 0; a < cnt_scratch.size();) {
        size_t b = a;
        while (b < cnt_scratch.size() && cnt_scratch[b] == cnt_scratch[a]) ++b;
        float& x = lg[cnt_scratch[a]];
        if (sp.pen_repeat != 1.0f) x = x > 0 ? x / sp.pen_repeat : x * sp.pen_repeat;
        x -= sp.pen_freq * static_cast<float>(b - a) + sp.pen_present;
        a = b;
    }
}

int df2_sample_or_verify(const float* lg, int V, const MtpSampleParams& sp, int draft_id, bool& accepted, std::mt19937_64& rng) {
    accepted = false;
    if (sp.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) {
            if (lg[i] > lg[best]) best = i;
        }
        if (draft_id >= 0 && best == draft_id) accepted = true;
        return best;
    }
    const int Ktop = std::min(std::max(1, sp.top_k), 64);
    int idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == Ktop && !(x > val[n - 1])) continue;
        int p = n < Ktop ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    double pr[64], z = 0.0;
    for (int i = 0; i < n; ++i) {
        pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / sp.temperature);
        z += pr[i];
    }
    int cut = n;
    if (sp.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && pr[c2] >= sp.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    if (sp.top_p < 1.0f) {
        double acc = 0.0;
        for (int i = 0; i < cut; ++i) {
            acc += pr[i] / z;
            if (acc >= sp.top_p) { cut = i + 1; break; }
        }
    }
    double zc = 0.0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double prob[64];
    int j_draft = -1;
    for (int i = 0; i < cut; ++i) {
        prob[i] = pr[i] / std::max(1e-30, zc);
        if (idx[i] == draft_id) j_draft = i;
    }
    if (draft_id >= 0) {
        const double p_d = (j_draft >= 0) ? prob[j_draft] : 0.0;
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        if (u < p_d) {
            accepted = true;
            return draft_id;
        }
        double rem_mass = 0.0;
        for (int i = 0; i < cut; ++i) {
            if (i != j_draft) rem_mass += prob[i];
        }
        if (rem_mass <= 1e-12) {
            accepted = true;
            return draft_id;
        }
        double r = std::uniform_real_distribution<double>(0.0, rem_mass)(rng);
        for (int i = 0; i < cut; ++i) {
            if (i == j_draft) continue;
            r -= prob[i];
            if (r <= 0.0) return idx[i];
        }
        for (int i = cut - 1; i >= 0; --i) {
            if (i != j_draft) return idx[i];
        }
        return draft_id;
    }
    double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (int i = 0; i < cut; ++i) {
        r -= prob[i];
        if (r <= 0.0) return idx[i];
    }
    return idx[cut - 1];
}

}  // namespace

const Q4Dflash2::Tensor* Q4Dflash2::find_opt(const std::string& name) const {
    for (const Tensor& t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const Q4Dflash2::Tensor& Q4Dflash2::find(const std::string& name) const {
    const Tensor* t = find_opt(name);
    if (!t) throw std::runtime_error("q4_dflash2_sy: missing tensor " + name);
    return *t;
}

const float* Q4Dflash2::f32(const std::string& name) const {
    return reinterpret_cast<const float*>(blob_ + find(name).off);
}

void Q4Dflash2::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs,
                     int ncols, void* qstream, const void* xq, const float* xd) const {
    K::Df2Mat mats[3];
    int n = 0;
    int n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = K::Df2Mat{blob_ + t.off, *o++, static_cast<int>(t.rows), t.dtype == "q4_0"};
        if (n == 0) n_in = static_cast<int>(t.cols);
        ++n;
    }
    K::df2_gemm(mats, n, xq, xd, n_in, ncols, qstream);
}

bool Q4Dflash2::load(const std::string& pack_path, int device, std::string& err, const std::string& tap_override) {
    destroy();
    device_ = device;
    if (cudaSetDevice(device_) != cudaSuccess) {
        err = "q4_dflash2_sy: cudaSetDevice failed";
        return false;
    }

    std::FILE* f = std::fopen(pack_path.c_str(), "rb");
    if (!f) { err = "q4_dflash2_sy: cannot open " + pack_path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};

    uint32_t hdr[3] = {};
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) {
        err = "q4_dflash2_sy: " + pack_path + " is not a DF2P v1 pack";
        return false;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) {
        err = "q4_dflash2_sy: truncated pack index";
        return false;
    }
    const long long data_off = 12LL + static_cast<long long>(hdr[2]);
    uint64_t total = 0;
    tensors_.clear();
    taps_.clear();
    tap_block_input_ = true;
    causal_attn_ = false;

    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1 = 0, v2 = 0, v3 = 0, v4 = 0;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden")          N_ = std::atoi(c);
            else if (key == "layers")     L_ = std::atoi(c);
            else if (key == "heads")      NH_ = std::atoi(c);
            else if (key == "kv_heads")   NKV_ = std::atoi(c);
            else if (key == "head_dim")   HD_ = std::atoi(c);
            else if (key == "inter")      I_ = std::atoi(c);
            else if (key == "window")     window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = static_cast<float>(std::atof(c));
            else if (key == "eps")        eps_ = static_cast<float>(std::atof(c));
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank")       rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab")      vocab_ = std::atoll(c);
            else if (key == "tap_style")  tap_block_input_ = (std::strcmp(c, "block-input") == 0 || std::strcmp(c, "block_input") == 0 || std::strcmp(c, "block") == 0);
            else if (key == "attention_mode" || key == "causal") {
                causal_attn_ = (std::strcmp(c, "causal") == 0 || std::strcmp(c, "1") == 0 || std::strcmp(c, "true") == 0);
            }
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) {
                    taps_.push_back(std::atoi(q));
                    while (*q && *q != ',') ++q;
                    if (*q == ',') ++q;
                }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            Tensor t;
            t.name = a; t.dtype = b;
            t.rows = v1; t.cols = v2;
            t.off = static_cast<uint64_t>(v3);
            t.bytes = static_cast<uint64_t>(v4);
            tensors_.push_back(std::move(t));
            total = std::max(total, static_cast<uint64_t>(v3) + static_cast<uint64_t>(v4));
        }
    }

    if (!tap_override.empty()) {
        if (tap_override == "output") tap_block_input_ = false;
        else if (tap_override == "block-input" || tap_override == "block_input" || tap_override == "block") tap_block_input_ = true;
    }

    if (tensors_.empty() || N_ != 2048 || NH_ != 16 || NKV_ != 2 || HD_ != 128 ||
        L_ <= 0 || L_ > 8 || group_ <= 0 || (N_ % group_) != 0 || window_ + 16 > kRing) {
        err = "q4_dflash2_sy: pack geometry mismatch (expected Qwen4-35B-A3B 16/2/128/2048, L<=8)";
        return false;
    }
    if (taps_.empty()) taps_ = {19, 23, 27, 31, 35};

    if (cudaMalloc(reinterpret_cast<void**>(&blob_), static_cast<size_t>(total)) != cudaSuccess || !blob_) {
        err = "q4_dflash2_sy: failed to allocate pack blob (" + std::to_string(total >> 20) + " MiB)";
        return false;
    }
    vram_ += total;

    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(static_cast<size_t>(max_bytes));
    uint8_t* tmp = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&tmp), static_cast<size_t>(max_bytes)) != cudaSuccess || !tmp) {
        err = "q4_dflash2_sy: upload staging cudaMalloc failed";
        destroy();
        return false;
    }
    struct TmpFree { uint8_t* p; ~TmpFree() { if (p) cudaFree(p); } } tmp_free{tmp};

    void* qdef = qptr_of(nullptr);
    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + static_cast<long long>(t.off), SEEK_SET);
#else
        fseeko(f, static_cast<off_t>(data_off + static_cast<long long>(t.off)), SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, static_cast<size_t>(t.bytes), f) != t.bytes) {
            err = "q4_dflash2_sy: pack truncated while reading " + t.name;
            destroy();
            return false;
        }
        if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {
            // Untiled Q4_0 selector codebooks ("selector codebooks: Q4_0 rows")
            if (cudaMemcpy(blob_ + t.off, stage.data(), static_cast<size_t>(t.bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "q4_dflash2_sy: H2D failed on " + t.name;
                destroy();
                return false;
            }
        } else if (t.dtype == "q4_0") {
            if (cudaMemcpy(tmp, stage.data(), static_cast<size_t>(t.bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "q4_dflash2_sy: H2D failed on " + t.name;
                destroy();
                return false;
            }
            K::df2_q4_tile(tmp, blob_ + t.off,
                           blob_ + t.off + static_cast<uint64_t>(t.rows) * static_cast<uint64_t>(t.cols) / 2,
                           static_cast<int>(t.cols), t.rows * t.cols / 32, qdef);
            cudaDeviceSynchronize();
            q4_ = true;
        } else if (t.dtype == "q8_0") {
            err = "q4_dflash2_sy: SYCL DFlash2 requires Q4_0 matrices; " + pack_path + " contains Q8_0";
            destroy();
            return false;
        } else {
            if (cudaMemcpy(blob_ + t.off, stage.data(), static_cast<size_t>(t.bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "q4_dflash2_sy: H2D failed on " + t.name;
                destroy();
                return false;
            }
        }
    }

    const Tensor* hp = find_opt("candidate_selector.hidden_projection.weight");
    const Tensor* pc = find_opt("candidate_selector.predecessor_codebook");
    const Tensor* sc = find_opt("candidate_selector.successor_codebook");
    has_selector_ = (hp != nullptr && pc != nullptr && sc != nullptr);
    cb_q4_ = has_selector_ && (pc->dtype == "q4_0");
    if (const char* am = std::getenv("STRATA_DF2_ATTN_CAUSAL"); am && am[0]) {
        causal_attn_ = (std::strcmp(am, "1") == 0 || std::strcmp(am, "causal") == 0);
    }
    return true;
}

std::vector<int> Q4Dflash2::capture_layers(int n_model_layers) const {
    const int nl = (n_model_layers > 0) ? n_model_layers : (target_ ? target_->cfg.n_layers : 40);
    std::vector<int> out;
    out.reserve(taps_.size());
    for (int r : taps_) {
        if (r < 0 || r >= nl - 1) continue;
        const int l = tap_block_input_ ? (r + 1) : r;
        if (l >= 0 && l < nl) out.push_back(l);
    }
    return out;
}

bool Q4Dflash2::init(const GpuModel& target, cudaStream_t stream, std::string& err, int draft_vocab) {
    if (!blob_) { err = "q4_dflash2_sy: load() must be called before init()"; return false; }
    if (target.cfg.D != N_) {
        err = "q4_dflash2_sy: target hidden dim mismatch";
        return false;
    }
    if (!target.embed.p) {
        err = "q4_dflash2_sy: embed_tokens pointer is null";
        return false;
    }
    if (cudaSetDevice(device_) != cudaSuccess) { err = "q4_dflash2_sy: cudaSetDevice failed"; return false; }

    target_ = &target;
    vocab_ = target.cfg.V;
    draft_vocab_ = (draft_vocab > 0 && draft_vocab < target.cfg.V) ? draft_vocab : target.cfg.V;
    if (const char* dv = std::getenv("STRATA_Q4_DF2_VOCAB"); dv && dv[0]) {
        const int v = std::atoi(dv);
        if (v > 0 && v < target.cfg.V) draft_vocab_ = v;
    }

    // Allocate all scratch & KV rings in ONE contiguous device slab (minimizes Level Zero USM handle overhead on Arc i915)
    size_t slab_bytes = 0;
    uint8_t* base = nullptr;
    auto carve_var = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        const size_t off = slab_bytes;
        slab_bytes += (n * sizeof(T) + 255) & ~size_t(255);
        if (base) *p = reinterpret_cast<T*>(base + off);
    };

    const size_t tap_w = taps_.size() * static_cast<size_t>(N_);
    const size_t max_blk_w = static_cast<size_t>(std::max({N_, I_, NH_ * HD_}));
    const size_t ds = static_cast<size_t>(dyn_stride());
    const size_t q8_head_bytes = static_cast<size_t>(kDrafts) * (N_ / 64) * sizeof(L::Q8Blk);

    auto layout_all = [&]() {
        for (int l = 0; l < L_; ++l) {
            carve_var(&kring_[l], static_cast<size_t>(NKV_) * kRing * HD_);
            carve_var(&vring_[l], static_cast<size_t>(NKV_) * kRing * HD_);
        }
        carve_var(&tag_, kRing);
        carve_var(&d_epoch_, 1);
        carve_var(&rope_inv_, 64);
        carve_var(&d_ctx_pos_, kCtxBatch);
        carve_var(&d_blk_pos_, kRows);
        carve_var(&d_blk_toks_, kRows);
        carve_var(&d_anchor_pos_, 1);
        carve_var(&d_anchor_tok_, 1);
        carve_var(&rt_ctx_, static_cast<size_t>(kCtxBatch) * 128);
        carve_var(&rt_blk_, static_cast<size_t>(kRows) * 128);
        carve_var(&xqc_, static_cast<size_t>(kCtxBatch) * std::max(tap_w, static_cast<size_t>(N_)) + 4096);
        carve_var(&xdc_, static_cast<size_t>(kCtxBatch) * (std::max(tap_w, static_cast<size_t>(N_)) / 32) + 64);
        carve_var(&fcy_, static_cast<size_t>(kCtxBatch) * N_);
        carve_var(&kc_, static_cast<size_t>(kCtxBatch) * NKV_ * HD_);
        carve_var(&vc_, static_cast<size_t>(kCtxBatch) * NKV_ * HD_);
        carve_var(&xqp_, static_cast<size_t>(kRows) * max_blk_w + 4096);
        carve_var(&xdp_, static_cast<size_t>(kRows) * (max_blk_w / 32) + 64);
        carve_var(&h_, static_cast<size_t>(kRows) * N_);
        carve_var(&h_rot_, static_cast<size_t>(kRows) * N_);
        carve_var(&xn_, static_cast<size_t>(kRows) * N_);
        carve_var(&dyn_, static_cast<size_t>(kRows) * ds);
        carve_var(&q_, static_cast<size_t>(kRows) * NH_ * HD_);
        carve_var(&qn_, static_cast<size_t>(kRows) * NH_ * HD_);
        carve_var(&k_, static_cast<size_t>(kRows) * NKV_ * HD_);
        carve_var(&v_, static_cast<size_t>(kRows) * NKV_ * HD_);
        carve_var(&kblk_, static_cast<size_t>(kRows) * NKV_ * HD_);
        carve_var(&o_, static_cast<size_t>(kRows) * N_);
        carve_var(&gate_, static_cast<size_t>(kRows) * I_);
        carve_var(&up_, static_cast<size_t>(kRows) * I_);
        carve_var(&mlp_, static_cast<size_t>(kRows) * N_);
        carve_var(&part_, static_cast<size_t>(K::kDf2PartChunks) * (NH_ / 4) * 32 * 130);
        carve_var(&fn_, static_cast<size_t>(kRows) * N_);
        uint8_t* q8p = nullptr;
        carve_var(&q8p, q8_head_bytes);
        d_q8_head_ = q8p;
        carve_var(&hsel_, static_cast<size_t>(kRows) * rank_);
        carve_var(&logits_, static_cast<size_t>(kDrafts) * draft_vocab_);
        carve_var(&topscratch_, static_cast<size_t>(kDrafts) * K::kDf2TopBlocks * K::kDf2TopK * 2);
        carve_var(&topval_, static_cast<size_t>(kDrafts) * K::kDf2TopK);
        carve_var(&toptok_, static_cast<size_t>(kDrafts) * K::kDf2TopK);
        carve_var(&d_out_tok_, kRows);
        carve_var(&d_out_prob_, kRows);
    };

    layout_all();
    const size_t total_slab = slab_bytes;
    if (cudaMalloc(reinterpret_cast<void**>(&slab_), total_slab) != cudaSuccess || !slab_) {
        err = "q4_dflash2_sy: failed to allocate scratch slab (" + std::to_string(total_slab >> 20) + " MiB)";
        destroy();
        return false;
    }
    vram_ += total_slab;
    base = slab_;
    slab_bytes = 0;
    layout_all();

    cudaMemsetAsync(slab_, 0, total_slab, stream);
    cudaMemsetAsync(tag_, 0xff, static_cast<size_t>(kRing) * sizeof(int64_t), stream);
    host_epoch_ = 1;
    pos_ = 0;
    cudaMemcpyAsync(d_epoch_, &host_epoch_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    K::df2_rope_inv(theta_, rope_inv_, qptr_of(stream));
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "q4_dflash2_sy: init sync failed";
        destroy();
        return false;
    }
    ready_ = true;
    return true;
}

void Q4Dflash2::destroy() {
    if (device_ >= 0) cudaSetDevice(device_);
    if (slab_) { cudaFree(slab_); slab_ = nullptr; }
    if (blob_) { cudaFree(blob_); blob_ = nullptr; }
    for (int l = 0; l < 8; ++l) { kring_[l] = vring_[l] = nullptr; }
    tensors_.clear();
    taps_.clear();
    target_ = nullptr;
    vram_ = 0;
    pos_ = 0;
    ready_ = false;
    device_ = -1;
}

void Q4Dflash2::reset(cudaStream_t stream) {
    pos_ = 0;
    if (!ready_) return;
    ++host_epoch_;
    cudaMemcpyAsync(d_epoch_, &host_epoch_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
}

bool Q4Dflash2::ingest_taps(const float* d_taps, int n, int pos0, cudaStream_t stream, std::string& err) {
    if (!ready_) { err = "q4_dflash2_sy: not initialized"; return false; }
    if (n <= 0) return true;
    try {
        void* qs = qptr_of(stream);
        const int tap_w = static_cast<int>(taps_.size()) * N_;
        for (int off = 0; off < n; off += kCtxBatch) {
            const int nb = std::min(kCtxBatch, n - off);
            K::df2_iota_pos(d_ctx_pos_, pos0 + off, nb, qs);
            K::df2_rope_table_inv(d_ctx_pos_, nb, rope_inv_, rt_ctx_, qs);
            K::df2_quant_rows(d_taps + static_cast<size_t>(off) * tap_w, tap_w, nb, xqc_, xdc_, qs);
            gemm({"fc.weight"}, {fcy_}, nb, qs, xqc_, xdc_);
            K::df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, nb, N_, eps_, xqc_, xdc_, qs);
            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const std::string kp = p + "self_attn.k_proj.weight";
                const std::string vp = p + "self_attn.v_proj.weight";
                gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, nb, qs, xqc_, xdc_);
                K::df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), d_ctx_pos_, rt_ctx_,
                               kring_[l], vring_[l], kRing, nb, NKV_, eps_, qs, tag_, d_epoch_);
            }
        }
        pos_ = pos0 + n;
    } catch (const std::exception& e) {
        err = std::string("q4_dflash2_sy::ingest_taps: ") + e.what();
        return false;
    }
    return true;
}

bool Q4Dflash2::draft_block(int anchor_tok, int pos_anchor, int max_k, float draft_conf,
                            int* out_toks, int& out_k, cudaStream_t stream, std::string& err) {
    out_k = 0;
    const int k_cap = std::max(0, std::min(max_k, kDrafts));
    if (k_cap <= 0) return true;
    try {
        void* qs = qptr_of(stream);
        const int B = kRows;
        int32_t h_pos[kRows], h_toks[kRows];
        for (int i = 0; i < B; ++i) {
            h_pos[i] = pos_anchor + i;
            h_toks[i] = (i == 0) ? anchor_tok : mask_token_;
        }
        cudaMemcpyAsync(d_blk_pos_, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_blk_toks_, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_anchor_pos_, &pos_anchor, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_anchor_tok_, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

        K::df2_rope_table_inv(d_blk_pos_, B, rope_inv_, rt_blk_, qs);

        L::embed_s8k(target_->embed.p, N_, d_blk_toks_, B, h_rot_, stream);
        L::fwht128(h_rot_, h_, B, N_, stream);

        K::df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, qs);
        const int ds = dyn_stride();
        const int ds_half = ds / 2;

        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight";
            const std::string mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp  = p + "self_attn.q_proj.weight";
            const std::string kp  = p + "self_attn.k_proj.weight";
            const std::string vp  = p + "self_attn.v_proj.weight";
            const std::string op  = p + "self_attn.o_proj.weight";
            const std::string gp  = p + "mlp.gate_proj.weight";
            const std::string up  = p + "mlp.up_proj.weight";
            const std::string dp  = p + "mlp.down_proj.weight";

            gemm({akp.c_str()}, {dyn_}, B, qs, xqp_, xdp_);
            K::df2_conv_quant(xn_, dyn_, ds, base_a, B, N_, group_, xqp_, xdp_, qs);
            gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, qs, xqp_, xdp_);
            K::df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                                rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, qs);
            K::df2_attention(qn_, kring_[l], vring_[l], kblk_, v_, d_anchor_pos_, kRing, window_,
                             NH_, NKV_, part_, xqp_, xdp_, qs, tag_, d_epoch_, causal_attn_);
            gemm({op.c_str()}, {o_}, B, qs, xqp_, xdp_);
            K::df2_conv_rms_quant(o_, dyn_ + ds_half, ds, base_a + 2 * N_, h_,
                                  f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, qs);

            gemm({mkp.c_str()}, {dyn_}, B, qs, xqp_, xdp_);
            K::df2_conv_quant(xn_, dyn_, ds, base_m, B, N_, group_, xqp_, xdp_, qs);
            gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, qs, xqp_, xdp_);
            K::df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, qs);
            gemm({dp.c_str()}, {mlp_}, B, qs, xqp_, xdp_);

            const std::string next_gamma = (l + 1 < L_)
                ? ("layers." + std::to_string(l + 1) + ".input_layernorm.weight")
                : std::string("norm.weight");
            K::df2_conv_rms_quant(mlp_, dyn_ + ds_half, ds, base_m + 2 * N_, h_,
                                  f32(next_gamma), (l + 1 < L_) ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, qs);
        }

        // Fused FWHT-128 + Q8_1 quantization on rows 1..kDrafts -> 7-token DP4A projection over target.head!
        L::quant_q8(fn_ + N_, static_cast<L::Q8Blk*>(d_q8_head_), kDrafts, N_, true, stream);
        DevMat head_sub = target_->head;
        head_sub.rows = draft_vocab_;
        gemv_dense(head_sub, d_q8_head_, true, kDrafts, logits_, draft_vocab_, stream);
        K::df2_topk(logits_, draft_vocab_, nullptr, kDrafts, topscratch_, topval_, toptok_, qs);

        int32_t h_tok[kDrafts] = {};
        float h_prob[kDrafts] = {};
        if (has_selector_) {
            K::df2_quant_rows(fn_ + N_, N_, kDrafts, xqp_, xdp_, qs);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, kDrafts, qs, xqp_, xdp_);
            const uint16_t* pred_cb = reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off);
            const uint16_t* succ_cb = reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off);
            K::df2_select(hsel_, topval_, toptok_, pred_cb, succ_cb, rank_, kDrafts,
                          d_anchor_tok_, d_out_tok_, d_out_prob_, qs, cb_q4_);
            cudaMemcpyAsync(h_tok, d_out_tok_, sizeof(h_tok), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_prob, d_out_prob_, sizeof(h_prob), cudaMemcpyDeviceToHost, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "q4_dflash2_sy: draft stream sync failed";
                return false;
            }
        } else {
            int32_t h_tk16[kDrafts * K::kDf2TopK] = {};
            float h_tv16[kDrafts * K::kDf2TopK] = {};
            cudaMemcpyAsync(h_tk16, toptok_, sizeof(h_tk16), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_tv16, topval_, sizeof(h_tv16), cudaMemcpyDeviceToHost, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "q4_dflash2_sy: draft stream sync failed";
                return false;
            }
            for (int i = 0; i < kDrafts; ++i) {
                h_tok[i] = h_tk16[i * K::kDf2TopK];
                float z = 0.0f;
                const float mx = h_tv16[i * K::kDf2TopK];
                for (int j = 0; j < K::kDf2TopK; ++j) z += std::exp(h_tv16[i * K::kDf2TopK + j] - mx);
                h_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
            }
        }

        float cum_prob = 1.0f;
        int keep_k = 0;
        for (int i = 0; i < k_cap; ++i) {
            cum_prob *= h_prob[i];
            if (i > 0 && draft_conf > 0.0f && cum_prob < draft_conf) break;
            out_toks[i] = h_tok[i];
            ++keep_k;
        }
        out_k = keep_k;
    } catch (const std::exception& e) {
        err = std::string("q4_dflash2_sy::draft_block: ") + e.what();
        return false;
    }
    return true;
}

bool Q4Dflash2::generate_greedy(Q4Engine& main_eng, int first_tok, int gen_tokens, int max_k, float draft_conf,
                                std::vector<int>& out_tokens, Df2Stats& stats, std::string& err) {
    if (gen_tokens <= 0) return true;
    out_tokens.push_back(first_tok);
    int emitted = 1;
    if (emitted >= gen_tokens) return true;

    cudaStream_t st = main_eng.stream();
    int cur_tok = first_tok;
    int draft_tok[kDrafts] = {};
    std::vector<int> win, v_top1;

    while (emitted < gen_tokens) {
        const int rem = gen_tokens - emitted;
        const int ctx_room = main_eng.opt.max_ctx - main_eng.pos();
        if (ctx_room <= 0) break;
        const int k_ask = std::max(0, std::min({max_k, rem - 1, ctx_room - 1, kDrafts}));
        int K = 0;

        const auto td0 = std::chrono::steady_clock::now();
        if (k_ask > 0) {
            if (!draft_block(cur_tok, main_eng.pos(), k_ask, draft_conf, draft_tok, K, st, err)) return false;
            stats.draft_proposed += K;
            for (int k = 0; k < K; ++k) stats.step_proposed[k]++;
        }
        stats.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        win.resize(static_cast<size_t>(1 + K));
        win[0] = cur_tok;
        for (int k = 0; k < K; ++k) win[static_cast<size_t>(1 + k)] = draft_tok[k];

        const auto tv0 = std::chrono::steady_clock::now();
        const int pos0 = main_eng.pos();
        if (K > 0) main_eng.checkpoint();
        if (!main_eng.forward_top1(win.data(), 1 + K, v_top1, err)) return false;

        int acc = 0;
        while (acc < K && v_top1[static_cast<size_t>(acc)] == draft_tok[acc]) {
            stats.draft_accepted++;
            stats.step_accepted[acc]++;
            ++acc;
        }
        stats.verify_cycles++;

        for (int j = 0; j < acc && emitted < gen_tokens; ++j) {
            out_tokens.push_back(draft_tok[j]);
            ++emitted;
        }
        const int next_tok = v_top1[static_cast<size_t>(acc)];
        if (emitted < gen_tokens) {
            out_tokens.push_back(next_tok);
            ++emitted;
        }

        const int commit_n = 1 + acc;
        if (K > 0) {
            if (!main_eng.rollback(commit_n, err)) return false;
        }
        if (main_eng.taps_dev()) {
            if (!ingest_taps(main_eng.taps_dev(), commit_n, pos0, st, err)) return false;
        }
        stats.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        cur_tok = next_tok;
    }
    return true;
}

bool Q4Dflash2::generate_serve(Q4Engine& main_eng, int first_tok, int max_more_tokens, int max_k, float draft_conf,
                               const MtpSampleParams& sp, std::mt19937_64& rng,
                               std::vector<int>& seq_tokens,
                               const std::function<bool(int)>& on_token,
                               const std::function<bool()>& should_stop,
                               bool& hit_nonfinite, Df2Stats& stats, std::string& err) {
    hit_nonfinite = false;
    if (max_more_tokens <= 0) return true;

    const int V = target_->cfg.V;
    const bool greedy_plain = sp.is_greedy_plain();
    cudaStream_t st = main_eng.stream();

    int cur_tok = first_tok;
    int emitted = 0;
    int draft_tok[kDrafts] = {};
    std::vector<int> win, v_top1, cnt_scratch;
    std::vector<float> v_logits;

    while (emitted < max_more_tokens) {
        if (should_stop && should_stop()) break;
        const int rem = max_more_tokens - emitted;
        const int ctx_room = main_eng.opt.max_ctx - main_eng.pos();
        if (ctx_room <= 0) break;
        const int k_ask = std::max(0, std::min({max_k, rem - 1, ctx_room - 1, kDrafts}));
        int K = 0;

        const auto td0 = std::chrono::steady_clock::now();
        if (k_ask > 0) {
            if (!draft_block(cur_tok, main_eng.pos(), k_ask, draft_conf, draft_tok, K, st, err)) return false;
            stats.draft_proposed += K;
            for (int k = 0; k < K; ++k) stats.step_proposed[k]++;
        }
        stats.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        win.resize(static_cast<size_t>(1 + K));
        win[0] = cur_tok;
        for (int k = 0; k < K; ++k) win[static_cast<size_t>(1 + k)] = draft_tok[k];

        const auto tv0 = std::chrono::steady_clock::now();
        const int pos0 = main_eng.pos();
        if (K > 0) main_eng.checkpoint();
        if (greedy_plain) {
            if (!main_eng.forward_top1(win.data(), 1 + K, v_top1, err)) return false;
        } else {
            if (!main_eng.forward(win.data(), 1 + K, 1 + K, &v_logits, err)) return false;
        }

        int acc = 0;
        int next_tok = 0;
        int pushed_round = 0;
        bool stop_cb = false;

        if (greedy_plain) {
            while (acc < K && v_top1[static_cast<size_t>(acc)] == draft_tok[acc]) {
                stats.draft_accepted++;
                stats.step_accepted[acc]++;
                ++acc;
            }
            next_tok = v_top1[static_cast<size_t>(acc)];
            for (int j = 0; j < acc && emitted < max_more_tokens; ++j) {
                seq_tokens.push_back(draft_tok[j]);
                ++emitted;
                ++pushed_round;
                if (on_token && !on_token(draft_tok[j])) { stop_cb = true; break; }
            }
            if (!stop_cb && emitted < max_more_tokens) {
                seq_tokens.push_back(next_tok);
                ++emitted;
                ++pushed_round;
                if (on_token && !on_token(next_tok)) stop_cb = true;
            }
        } else {
            for (int j = 0; j <= K; ++j) {
                float* row_lg = v_logits.data() + static_cast<size_t>(j) * V;
                if (!df2_finite_row(row_lg, V)) {
                    hit_nonfinite = true;
                    if (K > 0) (void)main_eng.rollback(0, err);
                    return true;
                }
                df2_apply_penalties(row_lg, V, sp, seq_tokens, cnt_scratch);
                if (j < K) {
                    bool ok_acc = false;
                    const int picked = df2_sample_or_verify(row_lg, V, sp, draft_tok[j], ok_acc, rng);
                    if (ok_acc) {
                        stats.draft_accepted++;
                        stats.step_accepted[j]++;
                        ++acc;
                        seq_tokens.push_back(draft_tok[j]);
                        ++emitted;
                        ++pushed_round;
                        if (on_token && !on_token(draft_tok[j])) { stop_cb = true; break; }
                        if (emitted >= max_more_tokens) { stop_cb = true; break; }
                    } else {
                        next_tok = picked;
                        seq_tokens.push_back(next_tok);
                        ++emitted;
                        ++pushed_round;
                        if (on_token && !on_token(next_tok)) stop_cb = true;
                        break;
                    }
                } else {
                    bool dummy = false;
                    next_tok = df2_sample_or_verify(row_lg, V, sp, -1, dummy, rng);
                    seq_tokens.push_back(next_tok);
                    ++emitted;
                    ++pushed_round;
                    if (on_token && !on_token(next_tok)) stop_cb = true;
                }
            }
        }
        stats.verify_cycles++;

        const int commit_n = std::max(0, std::min(1 + K, pushed_round));
        const bool more = !stop_cb && (emitted < max_more_tokens);

        if (K > 0) {
            if (!main_eng.rollback(commit_n, err)) return false;
        }
        if (commit_n > 0 && main_eng.taps_dev()) {
            if (!ingest_taps(main_eng.taps_dev(), commit_n, pos0, st, err)) return false;
        }
        stats.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

        if (!more) break;
        cur_tok = seq_tokens.back();
    }
    return true;
}

std::string Q4Dflash2::report() const {
    const std::vector<int> cap = capture_layers();
    std::ostringstream oss;
    oss << "DFlash2(q4lite sycl): L=" << L_ << " H=" << NH_ << "/" << NKV_ << "/" << HD_
        << " D=" << N_ << " fmt=" << (q4_ ? "Q4_0" : "F32")
        << " sel=" << (has_selector_ ? (cb_q4_ ? "Q4_0" : "BF16") : "top1")
        << " vocab=" << draft_vocab_
        << " vram=" << (vram_ >> 20) << "MiB " << (tap_block_input_ ? "block_in" : "out") << "=[";
    for (size_t i = 0; i < cap.size(); ++i) {
        if (i) oss << ",";
        oss << cap[i];
    }
    oss << "]";
    return oss.str();
}

}  // namespace strata::q4lite
