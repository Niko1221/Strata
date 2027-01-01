// ncx_df2.cpp - eager linear-only DFlash2 host path for standalone NemoChonk HIP.
#include "ncx_df2.hpp"
#include "ncx_df2_kernels.hpp"
#include "ncx_df2_tlwu_kernels.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "strata/kernels/dflash2.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ncx::df2 {
namespace {

bool cuda_ok(cudaError_t e, std::string& err, const char* what) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// h_meta_: [16..23] control, [24..39] block tokens. 16 positions don't fit at 8.
static constexpr int df2_block_pos(int B) { return B == 16 ? 40 : 8; }


}  // namespace

LinearDrafter::~LinearDrafter() {
    if (cs_) (void)cudaStreamSynchronize(cs_);
    auto fr = [](void* p) { if (p) (void)cudaFree(p); };
    fr(embedding_dev_); fr(embedding_rows_); fr(head_xh_); fr(logits_);
    fr(d_meta_); fr(tag_); fr(rt_ctx_); fr(rope_inv_d_);
    fr(xqp_); fr(xdp_); fr(xqc_); fr(xdc_);
    fr(fcy_); fr(kc_); fr(vc_); fr(h_); fr(xn_); fr(xc_); fr(dyn_);
    fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_); fr(o_); fr(gate_); fr(up_);
    fr(mlp_); fr(part_); fr(fn_); fr(topval_); fr(toptok_); fr(hsel_); fr(topscratch_);
    fr(landing_);
    for (int l = 0; l < kMaxLayers; ++l) { fr(kring_[l]); fr(vring_[l]); }
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    fr(blob_);
    if (cs_) cudaStreamDestroy(cs_);
}

const LinearDrafter::Tensor& LinearDrafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_) if (t.name == name) return t;
    throw std::runtime_error("ncx df2: missing tensor " + name);
}

const uint16_t* LinearDrafter::mask_embedding() const {
    for (const Tensor& t : tensors_)
        if (t.name == "mask_embedding" && t.dtype == "bf16" && t.rows * t.cols == N_)
            return reinterpret_cast<const uint16_t*>(blob_ + t.off);
    return nullptr;
}

uint64_t LinearDrafter::estimate_bytes(const std::string& path, uint64_t target_embedding_bytes,
                                       int max_rows, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "ncx df2: cannot open " + path; return 0; }
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); err = "ncx df2: seek failed"; return 0; }
    const long size = std::ftell(f);
    std::fclose(f);
    if (size <= 0) { err = "ncx df2: empty pack"; return 0; }
    if (max_rows < 1) max_rows = 1;
    // Supported NCX geometry is H=3072, five taps and V=262144; read the block
    // size and top-k from the index so DominicVonk (8x16) and tlwu (16x32)
    // reserve only the workspace they actually use.
    int block = 8, top_k = 16;
    {
        std::FILE* idx = std::fopen(path.c_str(), "rb");
        if (idx) {
            uint32_t hdr[3]{};
            if (std::fread(hdr, 4, 3, idx) == 3 && hdr[2] > 0 && hdr[2] <= (64u << 20)) {
                std::string index(hdr[2], ' ');
                if (std::fread(index.data(), 1, index.size(), idx) == index.size()) {
                    std::istringstream lines(index);
                    std::string line;
                    while (std::getline(lines, line)) {
                        char kind[8], key[64];
                        int val = 0;
                        if (std::sscanf(line.c_str(), "%7s %63s %d", kind, key, &val) == 3 && !std::strcmp(kind, "cfg")) {
                            if (!std::strcmp(key, "block")) block = val;
                            else if (!std::strcmp(key, "top_k")) top_k = val;
                        }
                    }
                }
            }
            std::fclose(idx);
        }
    }
    const uint64_t tap_rows = (uint64_t)max_rows * 5ull * 3072ull * sizeof(float);
    const uint64_t logits = (uint64_t)block * 262144ull * sizeof(float);
    const uint64_t workspace = (block == 16 && top_k == 32) ? (512ull << 20) : (256ull << 20);
    return (uint64_t)size + target_embedding_bytes + workspace + tap_rows + logits;
}

bool LinearDrafter::load(const std::string& path, int device, std::string& err) {
    if (loaded_) { err = "ncx df2: already loaded"; return false; }
    device_ = device;
    if (!cuda_ok(cudaSetDevice(device_), err, "ncx df2: cudaSetDevice")) return false;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "ncx df2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3]{};
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1 ||
        hdr[2] == 0 || hdr[2] > (64u << 20)) {
        err = "ncx df2: not a DF2P v1 pack"; return false;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, index.size(), f) != index.size()) { err = "ncx df2: short index"; return false; }
    const long data_off = 12 + (long)hdr[2];
    int block = 8, conv_kernel = 2, top_k = 16;
    bool reduction_explicit = false, capture_final_norm_explicit = false;
    uint64_t total = 0;
    std::istringstream lines(index);
    std::string line;
    while (std::getline(lines, line)) {
        std::istringstream row(line);
        std::string kind;
        row >> kind;
        if (kind == "cfg") {
            std::string key, value;
            if (!(row >> key >> value)) continue;
            if (key == "hidden") N_ = std::stoi(value);
            else if (key == "layers") L_ = std::atoi(value.c_str());
            else if (key == "heads") NH_ = std::atoi(value.c_str());
            else if (key == "kv_heads") NKV_ = std::atoi(value.c_str());
            else if (key == "head_dim") HD_ = std::atoi(value.c_str());
            else if (key == "inter") I_ = std::atoi(value.c_str());
            else if (key == "window") window_ = std::atoi(value.c_str());
            else if (key == "rope_theta") theta_ = (float)std::atof(value.c_str());
            else if (key == "eps") eps_ = (float)std::atof(value.c_str());
            else if (key == "conv_kernel") conv_kernel = std::atoi(value.c_str());
            else if (key == "block") block = std::atoi(value.c_str());
            else if (key == "top_k") top_k = std::atoi(value.c_str());
            else if (key == "conv_group") group_ = std::atoi(value.c_str());
            else if (key == "rank") rank_ = std::atoi(value.c_str());
            else if (key == "mask_token") mask_token_ = std::atoi(value.c_str());
            else if (key == "vocab") vocab_ = std::atoll(value.c_str());
            else if (key == "taps") {
                taps_.clear();
                for (const char* p = value.c_str(); *p;) {
                    taps_.push_back(std::atoi(p));
                    while (*p && *p != ',') ++p;
                    if (*p == ',') ++p;
                }
            } else if (key == "target_layers") target_layers_ = std::atoi(value.c_str());
            else if (key == "reduction") { reduction_ = value; reduction_explicit = true; }
            else if (key == "capture_final_norm") {
                capture_final_norm_ = std::atoi(value.c_str()) != 0;
                capture_final_norm_explicit = true;
            }
            else if (key == "causal") causal_ = std::atoi(value.c_str()) != 0;
            else if (key == "arch") arch_ = value;
            else if (key == "source") pack_source_ = value;
        } else if (kind == "t") {
            Tensor t;
            if (!(row >> t.name >> t.dtype >> t.rows >> t.cols >> t.off >> t.bytes) ||
                t.rows < 1 || t.cols < 1 || t.off % 16 || t.bytes == 0) {
                err = "ncx df2: invalid tensor index row"; return false;
            }
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    auto sorted = taps_;
    std::sort(sorted.begin(), sorted.end());
    if (taps_.empty() || !std::is_sorted(taps_.begin(), taps_.end()) || sorted.front() < 0 ||
        std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        err = "ncx df2: target taps must be distinct, nonnegative, and ascending"; return false;
    }
    const bool nemo_source = pack_source_.find("NemoChonk") != std::string::npos;
    if (reduction_ == "output" && nemo_source && !reduction_explicit) {
        reduction_ = "next_layer_mix";
        // NemoChonk's last target id is the final-norm sentinel 72, not a new
        // layer index.  Older packs did not carry target_layers in the index.
        if (target_layers_ == 0 && taps_.back() == 72) target_layers_ = 72;
    }
    if (reduction_ == "next_layer_mix" && target_layers_ == 0 && nemo_source && taps_.back() == 72)
        target_layers_ = 72;
    if (reduction_ == "next_layer_mix" && target_layers_ > 0 && taps_.back() == target_layers_ &&
        !capture_final_norm_explicit)
        capture_final_norm_ = true;
    if (tensors_.empty() || L_ < 1 || L_ > kMaxLayers || HD_ != 128 || NH_ < 4 || NH_ % 4 ||
        NKV_ < 1 || (NH_ / 4) % NKV_ != 0 || N_ < 512 || N_ > 3072 || N_ % 512 ||
        I_ <= 0 || I_ % 512 || group_ <= 0 || N_ % group_ || conv_stride() % 16 ||
        window_ < 1 || window_ > kRing - 16 || conv_kernel != 2 || rank_ != 256 ||
        vocab_ <= 0 || vocab_ > INT_MAX || mask_token_ < 0 || mask_token_ >= vocab_) {
        err = "ncx df2: unsupported DF2P geometry"; return false;
    }
    // Two supported NCX contracts:
    //   8x16 / non-causal / next_layer_mix: DominicVonk
    //   16x32 / causal / readout / arch A: tlwu
    const bool dominic = block == 8 && top_k == 16 && !causal_ &&
                         reduction_ == "next_layer_mix" && arch_.empty();
    const bool tlwu = block == 16 && top_k == 32 && causal_ &&
                      reduction_ == "readout" && !arch_.empty();
    if (!dominic && !tlwu) {
        err = "ncx df2: unsupported NCX block/selector/tap contract"; return false;
    }
    block_rows_ = block;
    top_k_ = top_k;
    try {
        auto matrix = [&](const std::string& name, int rows, int cols) {
            const Tensor& t = find(name);
            if ((t.dtype != "q8_0" && t.dtype != "q4_0") || t.rows != rows || t.cols != cols)
                throw std::runtime_error("ncx df2: bad matrix " + name);
        };
        auto vector = [&](const std::string& name, int elements) {
            const Tensor& t = find(name);
            if (t.dtype != "f32" || t.rows * t.cols != elements)
                throw std::runtime_error("ncx df2: unexpected vector " + name);
        };
        for (const Tensor& t : tensors_) {
            const bool quant = t.dtype == "q4_0" || t.dtype == "q8_0";
            const uint64_t ne = (uint64_t)t.rows * (uint64_t)t.cols;
            const bool book = t.name.find("_codebook") != std::string::npos;
            if ((quant && !book && (t.cols % 512 || t.rows % 16)) || (quant && t.cols % 32) ||
                t.bytes != (quant ? ne / 32 * (t.dtype == "q4_0" ? 18 : 34) : ne * (t.dtype == "bf16" ? 2 : 4)))
                throw std::runtime_error("ncx df2: invalid storage size for " + t.name);
            if (t.name == "mask_embedding" && (t.dtype != "bf16" || ne != (uint64_t)N_))
                throw std::runtime_error("ncx df2: invalid learned mask");
        }
        matrix("fc.weight", N_, (int)taps_.size() * N_);
        vector("hidden_norm.weight", N_); vector("norm.weight", N_);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const char* conv : {"attention_conv.", "mlp_conv."}) {
                matrix(p + conv + "kernel_projection.weight", conv_stride(), N_);
                vector(p + conv + "base_kernel", 4 * N_);
            }
            vector(p + "input_layernorm.weight", N_);
            vector(p + "post_attention_layernorm.weight", N_);
            vector(p + "self_attn.q_norm.weight", HD_);
            vector(p + "self_attn.k_norm.weight", HD_);
            matrix(p + "self_attn.q_proj.weight", NH_ * HD_, N_);
            matrix(p + "self_attn.k_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.v_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.o_proj.weight", N_, NH_ * HD_);
            matrix(p + "mlp.gate_proj.weight", I_, N_);
            matrix(p + "mlp.up_proj.weight", I_, N_);
            matrix(p + "mlp.down_proj.weight", N_, I_);
        }
        matrix("candidate_selector.hidden_projection.weight", rank_, N_);
        const auto& pred = find("candidate_selector.predecessor_codebook");
        const auto& succ = find("candidate_selector.successor_codebook");
        if ((pred.dtype != "bf16" && pred.dtype != "q4_0") || pred.dtype != succ.dtype ||
            pred.rows != vocab_ || succ.rows != vocab_ || pred.cols != rank_ || succ.cols != rank_)
            throw std::runtime_error("ncx df2: selector geometry mismatch");
    } catch (const std::exception& e) { err = e.what(); return false; }

    if (!cuda_ok(cudaMalloc((void**)&blob_, total), err, "ncx df2: pack allocation")) return false;
    blob_bytes_ = total; vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage((size_t)max_bytes);
    uint8_t* tmp = nullptr;
    if (!cuda_ok(cudaMalloc((void**)&tmp, (size_t)max_bytes), err, "ncx df2: upload scratch")) return false;
    struct TmpFree { uint8_t* p; ~TmpFree() { (void)cudaFree(p); } } tmp_free{tmp};
    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long)t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t)t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "ncx df2: pack shorter than index"; return false; }
        if (t.dtype == "q8_0") {
            if (!cuda_ok(cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice), err, "ncx df2: upload")) return false;
            strata::kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t)t.rows * t.cols,
                                         (int)t.cols, t.rows * t.cols / 32, nullptr);
            if (!cuda_ok(cudaDeviceSynchronize(), err, "ncx df2: Q8 tiling")) return false;
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {
            if (!cuda_ok(cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice), err, "ncx df2: codebook upload")) return false;
        } else if (t.dtype == "q4_0") {
            if (!cuda_ok(cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice), err, "ncx df2: upload")) return false;
            strata::kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t)t.rows * t.cols / 2,
                                         (int)t.cols, t.rows * t.cols / 32, nullptr);
            if (!cuda_ok(cudaDeviceSynchronize(), err, "ncx df2: Q4 tiling")) return false;
            q4_ = true;
        } else if (!cuda_ok(cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice), err, "ncx df2: upload")) {
            return false;
        }
    }
    return alloc(err) && (loaded_ = true);
}

bool LinearDrafter::alloc(std::string& err) {
    if (!cuda_ok(cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking), err, "ncx df2: stream")) return false;
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**)p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t B = (size_t)block_rows_, context_width = (size_t)taps_.size() * (size_t)N_;
    const size_t block_width = std::max({(size_t)N_, (size_t)NH_ * HD_, (size_t)I_});
    const int attn_chunks = strata::kernels::df2_attn_part_chunks(NKV_);
    bool ok = dev(&d_meta_, 64) && dev(&xqp_, B * block_width + 4096) &&
              dev(&xdp_, B * block_width / 32 + 64) && dev(&xqc_, B * context_width + 4096) &&
              dev(&xdc_, B * context_width / 32 + 64) && dev(&rt_ctx_, 2 * B * 128) &&
              dev(&rope_inv_d_, 64) && dev(&fcy_, B * N_) && dev(&kc_, B * NKV_ * HD_) &&
              dev(&vc_, B * NKV_ * HD_) && dev(&h_, B * N_) && dev(&xn_, B * N_) &&
              dev(&xc_, B * N_) && dev(&dyn_, B * conv_stride()) && dev(&q_, B * NH_ * HD_) &&
              dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) &&
              dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, (size_t)attn_chunks * (NH_ / 4) * 32 * 130) && dev(&fn_, B * N_) &&
              dev(&topval_, (B - 1) * (size_t)top_k_) && dev(&toptok_, (B - 1) * (size_t)top_k_) &&
              dev(&hsel_, (B - 1) * (size_t)rank_) &&
              dev(&topscratch_, B * tlwu::kTopBlocks * (size_t)tlwu::kTopK * 2) &&
              dev(&landing_, B * context_width);
    const size_t ring_bytes = (size_t)kRing * NKV_ * HD_ * sizeof(float);
    for (int l = 0; ok && l < L_; ++l)
        ok = cudaMalloc((void**)&kring_[l], ring_bytes) == cudaSuccess &&
             cudaMalloc((void**)&vring_[l], ring_bytes) == cudaSuccess;
    if (ok) vram_ += 2ull * L_ * ring_bytes;
    if (!ok || !cuda_ok(cudaMalloc((void**)&tag_, (size_t)kRing * sizeof(int64_t)), err, "ncx df2: tags")) {
        if (err.empty()) err = "ncx df2: draft buffers do not fit in VRAM";
        return false;
    }
    vram_ += (size_t)kRing * sizeof(int64_t);
    void* host = nullptr; void* device_alias = nullptr;
    if (cudaHostAlloc(&host, 64 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(&device_alias, host, 0) != cudaSuccess) { err = "ncx df2: mapped metadata"; return false; }
    h_meta_ = (int32_t*)host; m_meta_ = (int32_t*)device_alias;
    host = nullptr; device_alias = nullptr;
    if (cudaHostAlloc(&host, 512 * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(&device_alias, host, 0) != cudaSuccess) { err = "ncx df2: output staging"; return false; }
    h_out_ = (int32_t*)host; out_tok_ = (int32_t*)device_alias; out_prob_ = (float*)device_alias + 16;
    rt_blk_ = rt_ctx_ + B * 128;
    if (!cuda_ok(cudaMemset(tag_, 0xff, (size_t)kRing * sizeof(int64_t)), err, "ncx df2: ring reset")) return false;
    for (int l = 0; l < L_; ++l) {
        (void)cudaMemset(kring_[l], 0, ring_bytes);
        (void)cudaMemset(vring_[l], 0, ring_bytes);
    }
    strata::kernels::df2_rope_inv(theta_, rope_inv_d_, nullptr);
    return cuda_ok(cudaDeviceSynchronize(), err, "ncx df2: initialization");
}

bool LinearDrafter::alloc_target(std::string& err) {
    if (!target_.embedding_host || !target_.e8p || !target_.head_q || !target_.head_sc) {
        err = "ncx df2: incomplete target binding"; return false;
    }
    if (target_.embedding_cols != N_ || target_.head_cols != N_ || target_.head_rows != vocab_) {
        err = "ncx df2: target/drafter geometry mismatch"; return false;
    }
    embedding_row_bytes_ = (size_t)::ncx::matrix_bytes(target_.embedding_code, 1, N_);
    if (embedding_row_bytes_ == 0 || target_.embedding_bytes % embedding_row_bytes_ != 0 ||
        target_.embedding_bytes / embedding_row_bytes_ < (uint64_t)vocab_) {
        err = "ncx df2: target embedding shape mismatch"; return false;
    }
    if (!cuda_ok(cudaMalloc((void**)&embedding_dev_, (size_t)target_.embedding_bytes), err, "ncx df2: embedding allocation")) return false;
    vram_ += target_.embedding_bytes;
    if (!cuda_ok(cudaMemcpy(embedding_dev_, target_.embedding_host, (size_t)target_.embedding_bytes, cudaMemcpyHostToDevice), err, "ncx df2: embedding upload")) return false;
    if (!cuda_ok(cudaMalloc((void**)&embedding_rows_, (size_t)block_rows_ * embedding_row_bytes_), err, "ncx df2: embedding rows")) return false;
    vram_ += (size_t)block_rows_ * embedding_row_bytes_;
    if (!cuda_ok(cudaMalloc((void**)&head_xh_, (size_t)block_rows_ * (size_t)N_ * sizeof(float)), err, "ncx df2: head scratch")) return false;
    if (!cuda_ok(cudaMalloc((void**)&logits_, (size_t)block_rows_ * (size_t)vocab_ * sizeof(float)), err, "ncx df2: logits")) return false;
    vram_ += (size_t)block_rows_ * ((size_t)N_ + (size_t)vocab_) * sizeof(float);
    head_q_ = target_.head_q; head_sc_ = target_.head_sc;
    head_rows_ = target_.head_rows; head_cols_ = target_.head_cols; head_fwht_ = target_.head_fwht;
    bound_ = true;
    return cuda_ok(cudaStreamSynchronize(cs_), err, "ncx df2: target initialization");
}

bool LinearDrafter::bind_target(const Target& target, std::string& err) {
    if (bound_) { err = "ncx df2: target already bound"; return false; }
    target_ = target;
    return alloc_target(err);
}

void LinearDrafter::embed_target_rows(const int32_t* tokens, int n, float* out, cudaStream_t cs) {
    launch_gather_raw_rows(embedding_dev_, tokens, n, embedding_row_bytes_, embedding_rows_, cs);
    ::ncx::launch_decode_f32(target_.embedding_code, embedding_rows_, n, N_, target_.embedding_fwht, target_.e8p, out, cs);
    // NCX and Splash both round the target embedding to BF16 before the draft
    // consumes it.  Decode in FP32 for the FWHT, then apply that same rounding
    // boundary and widen exactly.  A rotated target row is H(E), so the decode's
    // FWHT returns E in the original embedding coordinates.  The checkpoint's
    // learned mask is already a BF16 row in those same coordinates (training
    // builds it beside the original BF16 tok_embeddings row); do not rotate it
    // a second time when replacing the mask-token rows.
    launch_bf16_round_f32_inplace(out, (int64_t)n * N_, cs);
    if (const uint16_t* mask = mask_embedding())
        launch_mask_rows(mask, tokens, mask_token_, n, N_, out, cs);
}

void LinearDrafter::run_head(const float* hidden, int n, float* logits, cudaStream_t cs) {
    const float* x = hidden;
    if (head_fwht_) {
        ::ncx::launch_xprep_f32(hidden, n, head_cols_, head_fwht_, head_xh_, cs);
        x = head_xh_;
    }
    ::ncx::launch_gemv_q8_f32(head_q_, head_sc_, x, n, head_rows_, head_cols_, logits, cs);
}

void LinearDrafter::copy_meta(cudaStream_t cs) {
    // Copy all 64 entries: 16-row tokens end at 39 and positions at 55.
    copy_i32_from_mapped_ncx(d_meta_, m_meta_, 64, cs);
}

void LinearDrafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs,
                         int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool prefer_tc) {
    strata::kernels::Df2Mat mats[3]{};
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = strata::kernels::Df2Mat{blob_ + t.off, *o++, (int)t.rows, t.dtype == "q4_0"};
        if (n == 0) n_in = (int)t.cols;
        ++n;
    }
    strata::kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs, prefer_tc);
}

bool LinearDrafter::record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos) {
    for (int l = 0; l < L_; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        gemm({(p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str()},
             {kc_, vc_}, n, cs, xq, xd, false);
        strata::kernels::df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_,
                                     kring_[l], vring_[l], kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 18);
    }
    return true;
}

bool LinearDrafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err) {
    try {
        const int tap_n = (int)taps_.size() * N_;
        strata::kernels::df2_rope_table_inv(d_meta_, n, rope_inv_d_, rt_ctx_, cs);
        strata::kernels::df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_, false);
        strata::kernels::df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, cs);
        return record_kv(n, cs, xqc_, xdc_, d_meta_);
    } catch (const std::exception& e) { err = e.what(); return false; }
}

bool LinearDrafter::record_block(cudaStream_t cs, std::string& err, bool rope, int head_rows) {
    try {
        const int B = block_rows_, ND = B - 1;
        // Only the drafted rows the window picker can reach need the (vocab-wide) head,
        // top-k and selector; the block layers themselves always run all B rows.
        const int ND_run = (head_rows > 0 && head_rows < ND) ? head_rows : ND;
        if (rope) strata::kernels::df2_rope_table_inv(d_meta_ + df2_block_pos(B), B, rope_inv_d_, rt_blk_, cs);
        embed_target_rows(d_meta_ + 24, B, h_, cs);
        strata::kernels::df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, cs);
        const int q_w = NH_ * HD_, kv_w = NKV_ * HD_, q_stride = q_w / 32;
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            gemm({(p + "attention_conv.kernel_projection.weight").c_str()}, {dyn_}, B, cs, xqp_, xdp_, false);
            strata::kernels::df2_conv_quant(xn_, dyn_, conv_stride(), base_a, B, N_, group_, xqp_, xdp_, cs);
            gemm({(p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(),
                  (p + "self_attn.v_proj.weight").c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            strata::kernels::df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                                              rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
            if (B == 16) {
                // The 8-row attention kernel is reused for each half of tlwu's
                // 16-row causal block.  Staging the first half into the KV ring
                // lets the second half attend to it with the same tag/epoch check.
                strata::kernels::df2_kv_ring(k_, v_, f32(p + "self_attn.k_norm.weight"), d_meta_ + df2_block_pos(B), rt_blk_,
                                             kring_[l], vring_[l], kRing, 8, NKV_, eps_, cs, tag_, d_meta_ + 18);
                strata::kernels::df2_attention(qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, window_,
                                               NH_, NKV_, part_, xqp_, xdp_, cs, tag_, d_meta_ + 18, causal_);
                strata::kernels::df2_attention(qn_ + 8 * q_w, kring_[l], vring_[l], kblk_ + 8 * kv_w, v_ + 8 * kv_w,
                                               d_meta_ + 23, kRing, window_, NH_, NKV_, part_,
                                               xqp_ + 8 * q_w, xdp_ + 8 * q_stride, cs, tag_, d_meta_ + 18, causal_);
            } else {
                strata::kernels::df2_attention(qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, window_,
                                               NH_, NKV_, part_, xqp_, xdp_, cs, tag_, d_meta_ + 18, causal_);
            }
            gemm({(p + "self_attn.o_proj.weight").c_str()}, {o_}, B, cs, xqp_, xdp_);
            strata::kernels::df2_conv_rms_quant(o_, dyn_ + conv_stride() / 2, conv_stride(), base_a + 2 * N_, h_,
                                        f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            gemm({(p + "mlp_conv.kernel_projection.weight").c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            strata::kernels::df2_conv_quant(xn_, dyn_, conv_stride(), base_m, B, N_, group_, xqp_, xdp_, cs);
            gemm({(p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            strata::kernels::df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs);
            gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : "norm.weight";
            strata::kernels::df2_conv_rms_quant(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_m + 2 * N_, h_,
                                        f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, cs);
        }
        // The target head and the selector both consume the final normalized
        // rows as BF16 values widened to FP32.  Keep the drafter core FP32, but
        // apply the same boundary rounding before either consumer.
        launch_bf16_round_f32_inplace(fn_ + N_, (int64_t)ND_run * N_, cs);
        strata::kernels::df2_quant_rows(fn_ + N_, N_, ND_run, xqp_, xdp_, cs);
        run_head(fn_ + N_, ND_run, logits_, cs);
        const auto& pred = find("candidate_selector.predecessor_codebook");
        const auto& succ = find("candidate_selector.successor_codebook");
        if (B == 16) {
            tlwu::launch_topk32(logits_, (int)vocab_, topscratch_, topval_, toptok_, ND_run, cs);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ND_run, cs, xqp_, xdp_);
            tlwu::launch_select32(hsel_, topval_, toptok_,
                                  reinterpret_cast<const uint16_t*>(blob_ + pred.off),
                                  reinterpret_cast<const uint16_t*>(blob_ + succ.off), rank_, ND_run,
                                  d_meta_ + 16, out_tok_, out_prob_, reinterpret_cast<float*>(topscratch_),
                                  pred.dtype == "q4_0", cs);
        } else {
            strata::kernels::df2_topk(logits_, (int)vocab_, nullptr, ND_run, topscratch_, topval_, toptok_, cs);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ND_run, cs, xqp_, xdp_);
            strata::kernels::df2_select(hsel_, topval_, toptok_,
                                reinterpret_cast<const uint16_t*>(blob_ + pred.off),
                                reinterpret_cast<const uint16_t*>(blob_ + succ.off), rank_, ND_run,
                                d_meta_ + 16, out_tok_, out_prob_, cs, pred.dtype == "q4_0",
                                reinterpret_cast<float*>(topscratch_));
        }
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

bool LinearDrafter::context(const float* taps, int n, int64_t pos0, std::string& err) {
    if (!loaded_ || !bound_ || !taps || n < 1) { err = "ncx df2: invalid context request"; return false; }
    const int tap_n = (int)taps_.size() * N_;
    for (int r0 = 0; r0 < n; r0 += kRows) {
        const int m = std::min(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t)(pos0 + r0 + i);
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        copy_meta(cs_);
        if (!record_context(taps + (size_t)r0 * tap_n, m, cs_, err)) return false;
        if (!cuda_ok(cudaStreamSynchronize(cs_), err, "ncx df2: context sync")) return false;
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool LinearDrafter::draft_block_only(int64_t position, int32_t anchor, int32_t* drafts, float* probs, std::string& err, int head_rows) {
    if (!bound_ || !drafts) { err = "ncx df2: not bound"; return false; }
    if (!cuda_ok(cudaStreamSynchronize(cs_), err, "ncx df2: pending work")) return false;
    const int B = block_rows_;
    for (int i = 0; i < 8; ++i) h_meta_[i] = 0;
    for (int i = 0; i < B; ++i) {
        h_meta_[df2_block_pos(B) + i] = (int32_t)(position + i);
        h_out_[i] = -1; ((float*)h_out_)[16 + i] = 0.0f;
    }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t)(have_ctx_ > 0 ? std::min<int64_t>(position, have_ctx_) : position);
    if (B == 16) h_meta_[23] = (int32_t)(position + 8);
    h_meta_[18] = epoch_; h_meta_[20] = h_meta_[21] = 0;
    h_meta_[24] = anchor;
    for (int i = 1; i < B; ++i) h_meta_[24 + i] = mask_token_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    copy_meta(cs_);
    if (!record_block(cs_, err, true, head_rows)) return false;
    if (!cuda_ok(cudaStreamSynchronize(cs_), err, "ncx df2: draft sync")) return false;
    for (int i = 0; i < B - 1; ++i) {
        drafts[i] = h_out_[i];
        if (probs) probs[i] = ((float*)h_out_)[16 + i];
    }
    return true;
}

bool LinearDrafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor,
                          int32_t* drafts, float* probs, std::string& err) {
    if (n_new < 1 || n_new > kRows) { err = "ncx df2: context rows must be 1..8"; return false; }
    return context(taps, n_new, pos0, err) && draft_block_only(pos0 + n_new, anchor, drafts, probs, err);
}

void LinearDrafter::reset() {
    ++epoch_;
    have_ctx_ = ring_hi_ = 0;
    if (cs_ && tag_) {
        (void)cudaMemsetAsync(tag_, 0xff, (size_t)kRing * sizeof(int64_t), cs_);
        (void)cudaStreamSynchronize(cs_);
    }
}

}  // namespace ncx::df2
