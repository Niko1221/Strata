// sycl/src/core/dflash2.cpp - the DFlash2 drafter on an Intel GPU.  Port of src/core/dflash2.cpp; see sycl/include/strata/core/dflash2.hpp for the differences.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/dflash2.hpp"
#include "../qwen4_bmg.hpp"
#include "../kernels/qwen4_tree.hpp"
#include "../kernels/qwen4_draft_paths.hpp"
#include "strata/core/dflash2_attention_mode.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/expert_cache.hpp"
#include "../kernels/qwen4_draft_head.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dflash2_pair.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kMetaInts = 32;
constexpr int kTableFloats = 16 * 128;   // 16 rows x [cos 64, sin 64]
constexpr size_t kMetaBytes = (size_t) (kMetaInts + kTableFloats) * 4;

bool finish_capture(sycl::queue* cs, bool ok, dpct::experimental::command_graph_exec_ptr& exec, std::string& err) {
    dpct::experimental::command_graph_ptr graph = nullptr;
    int ce = 0;
    try {
        ce = DPCT_CHECK_ERROR(dpct::experimental::end_recording(cs, &graph));
        if (!ok) { delete graph; return false; }
        if (ce != 0) { delete graph; err = "dflash2: end capture"; return false; }
        exec = new sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>(graph->finalize());
        delete graph;
    } catch (const std::exception& e) {
        delete graph;
        err = std::string("dflash2: capture: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace

Dflash2Drafter::~Dflash2Drafter() try {
    if (device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) cs_->wait();
    if (batch_round_done_) batch_round_done_->wait();
    if (batch_owner_) {
        batch_owner_->cs_->wait();
        batch_owner_->clear_batch_graphs();
    }
    clear_batch_graphs();
    for (auto& by_rows : exec_)
        for (auto& graph : by_rows) delete graph;
    for (auto& by_rows : exec_without_head_)
        for (auto& graph : by_rows) delete graph;
    for (auto graph : exec_greedy_) delete graph;
    auto fr = [&](void* p) { if (p) sycl::free(p, *cs_); };
    if (!shared_weights_) {
        fr(blob_);
        if (dhead_) kernels::native_q6_k_unpack(dhead_);   // a planar draft head (#5286) is in the planar registry under its address
        fr(dvocab_);
        fr(dhead_);
    }
    fr(screen_);
    fr(q4_panels_);
    fr(slab_);   // every work buffer, the rings and the rebuild scratch live in the slab
    fr(logits_);
    fr(batch_xq_);
    fr(batch_logits_);
    if (h_logq_) sycl::free(h_logq_, *cs_);
    if (h_logd_) sycl::free(h_logd_, *cs_);
    if (h_meta_) strata::host_free_polled(h_meta_, *cs_);
    if (h_out_) strata::host_free_polled(h_out_, *cs_);
    if (cs_) dpct::get_current_device().destroy_queue(cs_);
} catch (...) {
}

void Dflash2Drafter::clear_batch_graphs() {
    for (const auto& entry : batch_exec_) delete entry.second.exec;
    batch_exec_.clear();
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) try {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    const long data_off = 12 + (long) hdr[2];
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
    causal_ = dflash2_causal_attention(mode ? mode : "", kGeometryName);
    if (tensors_.empty() || taps_.empty() || L_ < 1 || L_ > 8 ||
        HD_ != 128 || NH_ < 4 || NH_ % 4 != 0 ||
        NKV_ < 1 || (NH_ / 4) % NKV_ != 0 || (int64_t) NH_ + NKV_ > 65535 ||
        N_ < 512 || N_ > 3072 || N_ % 512 != 0 ||
        I_ <= 0 || I_ % 512 != 0 || group_ <= 0 || N_ % group_ != 0 || conv_stride() % 16 != 0 ||
        rank_ != 256 || window_ < 1 || window_ + 16 > kRing || vocab_ <= 0) {
        err = "dflash2: unsupported DF2P geometry (check attention heads, 512-wide GEMM tiles, convolution, block, window and selector)";
        return false;
    }
    try {
        const auto& pred = find("candidate_selector.predecessor_codebook");
        const auto& succ = find("candidate_selector.successor_codebook");
        if ((pred.dtype != "bf16" && pred.dtype != "q4_0") || pred.dtype != succ.dtype ||
            pred.rows != vocab_ || succ.rows != vocab_ || pred.cols != rank_ || succ.cols != rank_)
            throw std::runtime_error("dflash2: selector codebooks disagree with the pack geometry");
        cb_q4_ = (pred.dtype == "q4_0");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cs_ == nullptr) cs_ = dpct::get_current_device().create_queue(true);
    blob_ = sycl::malloc_device<uint8_t>(total, *cs_);
    if (blob_ == nullptr) { err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = sycl::malloc_device<uint8_t>(max_bytes, *cs_);
    if (tmp == nullptr) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; sycl::queue* q; ~TmpFree() { sycl::free(p, *q); } } tmp_free{tmp, cs_};
    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
        if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {
            // Selector codebooks as Q4_0 rows stay in row-major block order (read row-by-row by df2_select).
            cs_->memcpy(blob_ + t.off, stage.data(), t.bytes).wait();
        } else if (t.dtype == "q4_0") {   // GGML Q4_0 blocks -> the tiled nibble plane at the tensor's offset, then the d plane (same total bytes)
            cs_->memcpy(tmp, stage.data(), t.bytes).wait();
            kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, cs_);
            cs_->wait();
        } else if (t.dtype == "q8_0") {
            cs_->memcpy(tmp, stage.data(), t.bytes).wait();
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, cs_);
            cs_->wait();
        } else {
            cs_->memcpy(blob_ + t.off, stage.data(), t.bytes).wait();
        }
    }
    if (const char* e = std::getenv("STRATA_DF2_TIMING"); e && e[0] == '1') timing_ = true;
    return alloc(err);
} catch (const std::exception& e) {
    err = std::string("dflash2: ") + e.what();
    return false;
}

bool Dflash2Drafter::alloc(std::string& err) try {
    // One device allocation for all of the drafter's work buffers, rings and the rebuild scratch: on the Arc A-series (i915) the host cost of every
    // kernel launch grows with the number of live device allocations (12 us with none, 131 us with 300), and the eager prompt path launches a lot.
    // A first pass adds the sizes up, the second hands out 256-byte aligned pieces.
    size_t slab_bytes = 0;
    uint8_t* slab = nullptr;
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        const size_t off = slab_bytes;
        slab_bytes += (n * sizeof(T) + 255) & ~(size_t) 255;
        if (slab != nullptr) *p = reinterpret_cast<T*>(slab + off);
        return true;
    };
    const size_t B = kRows;
    const size_t rb_cap = (size_t) kRing + kRows;
    const size_t max_in = std::max<size_t>(taps_.size() * (size_t) N_, (size_t) std::max(I_, NH_ * HD_));
    const size_t cstride = (size_t) conv_stride();
    const size_t n_hgroups = (size_t) (NH_ / 4);
    auto carve = [&]() {
        bool ok = dev(&d_meta_, (size_t) kMetaInts + kTableFloats) && dev(&d_out_, 64) && dev(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096) &&
              dev(&xqp_, max_in * 8 + 4096) && dev(&xdp_, (max_in / 32) * 8 + 64) && dev(&xqc_, max_in * 8 + 4096) && dev(&xdc_, (max_in / 32) * 8 + 64) &&
              dev(&fcy_, B * N_) && dev(&kc_, B * NKV_ * HD_) && dev(&vc_, B * NKV_ * HD_) && dev(&h_, B * N_) && dev(&xn_, B * N_) &&
              dev(&dyn_, B * cstride) && dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, (size_t) kernels::kDf2PartChunks * n_hgroups * 32 * 130) && dev(&fn_, B * N_) && dev(&topval_, kDrafts * 16) && dev(&toptok_, kDrafts * 16) &&
              dev(&hsel_, kDrafts * rank_) && dev(&topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2) && dev(&tag_, (size_t) kRing);
    for (int l = 0; ok && l < L_; ++l) ok = dev(&kring_[l], (size_t) kRing * NKV_ * HD_) && dev(&vring_[l], (size_t) kRing * NKV_ * HD_);
        ok = ok && dev(&rb_q_, rb_cap * (size_t) N_) && dev(&rb_d_, rb_cap * (size_t) (N_ / 32)) && dev(&rb_pos_, rb_cap);
        if (shared_weights_) ok = ok && dev(&slot_taps_, B * taps_.size() * (size_t) N_);
        return ok;
    };
    carve();
    const size_t slab_total = slab_bytes;
    slab_ = sycl::malloc_device<uint8_t>(slab_total, *cs_);
    if (slab_ == nullptr) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    slab = slab_;
    slab_bytes = 0;
    const bool ok = carve();
    vram_ += slab_total;
    rb_bytes_ = rb_cap * ((size_t) N_ + (size_t) (N_ / 32) * sizeof(float) + sizeof(int32_t));
    if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    // A prompt tile and a rewind never run concurrently. Reserve pinned host
    // staging for the tile only on eligible Qwen4 drafters. The GPU payload
    // fits in the existing ring rebuild scratch.
    const char* tiles = std::getenv("STRATA_SYCL_QWEN4_DF2_PROMPT");
    prompt_tiles_ = tiles && tiles[0] == '1' && !shared_weights_ && N_ == 2048 && taps_.size() == 5 &&
                    NKV_ == 2 && HD_ == 128 && L_ == 5 && cs_->is_in_order() && qwen4_bmg::supported(cs_->get_device());
    const size_t table_bytes = prompt_tiles_ ? kPromptRows * (128 * sizeof(float) + sizeof(int32_t)) : 0;
    h_meta_ = (int32_t*) strata::host_malloc_polled(kMetaBytes + table_bytes, *cs_);
    h_out_ = (int32_t*) strata::host_malloc_polled(64 * 4, *cs_);
    if (h_meta_ == nullptr || h_out_ == nullptr) { err = "dflash2: host staging"; return false; }
    std::memset(h_meta_, 0, kMetaBytes);
    std::memset(h_out_, 0, 64 * 4);
    rt_ctx_ = reinterpret_cast<float*>(d_meta_ + kMetaInts);
    rt_blk_ = rt_ctx_ + B * 128;
    cs_->memset(d_meta_, 0, kMetaBytes);
    cs_->memset(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    for (int64_t& t : slot_pos_) t = -1;
    if (const char* e = std::getenv("STRATA_DF2_RING_LOG"); e && e[0] == '0') log_on_ = false;
    if (const char* e = std::getenv("STRATA_DF2_LOG_MIB"); e && e[0]) stash_budget_ = (uint64_t) std::max(0, std::atoi(e)) << 20;
    if (log_on_) {
        const size_t rows = prompt_tiles_ ? kPromptRows : kRows;
        h_logq_ = sycl::malloc_host<int8_t>(rows * N_, *cs_);
        h_logd_ = sycl::malloc_host<float>(rows * (N_ / 32), *cs_);
        if (h_logq_ == nullptr || h_logd_ == nullptr) {
            if (h_logq_) sycl::free(h_logq_, *cs_);
            if (h_logd_) sycl::free(h_logd_, *cs_);
            h_logq_ = nullptr; h_logd_ = nullptr; log_on_ = false;
            std::fprintf(stderr, "strata dflash2: the ring log's staging does not fit in host memory: the log is off\n");
        }
    }
    cs_->memset(xqp_, 0, max_in * 8 + 4096);
    cs_->memset(xdp_, 0, ((max_in / 32) * 8 + 64) * 4);
    cs_->memset(xqc_, 0, max_in * 8 + 4096);
    cs_->memset(xdc_, 0, ((max_in / 32) * 8 + 64) * 4);
    for (int l = 0; l < L_; ++l) { cs_->memset(kring_[l], 0, (size_t) kRing * NKV_ * HD_ * 4); cs_->memset(vring_[l], 0, (size_t) kRing * NKV_ * HD_ * 4); }
    cs_->wait();
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2: ") + e.what();
    return false;
}

bool Dflash2Drafter::clone_alloc(const Dflash2Drafter& parent, std::string& err) try {
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_;
    HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_; group_ = parent.group_;
    rank_ = parent.rank_; mask_token_ = parent.mask_token_; theta_ = parent.theta_; eps_ = parent.eps_;
    taps_ = parent.taps_; vocab_ = parent.vocab_; tensors_ = parent.tensors_;
    for (auto& t : tensors_) t.panel = nullptr;
    cb_q4_ = parent.cb_q4_; causal_ = parent.causal_; timing_ = parent.timing_;
    shared_weights_ = true;
    blob_ = parent.blob_;
    cs_ = dpct::get_current_device().create_queue(true);
    return alloc(err);
} catch (const std::exception& e) {
    err = std::string("dflash2 slot allocation: ") + e.what();
    return false;
}

bool Dflash2Drafter::clone_bind(const Dflash2Drafter& parent, int max_drafts, std::string& err) try {
    const OnDevice on_device(device_);
    embed_ = parent.embed_; head_w_ = parent.head_w_; head_type_ = parent.head_type_;
    n_dvocab_ = parent.n_dvocab_; dvocab_ = parent.dvocab_; dhead_ = parent.dhead_;
    const size_t count = (size_t) kDrafts * (size_t) n_dvocab_;
    logits_ = sycl::malloc_device<float>(count, *cs_);
    if (logits_ == nullptr) { err = "dflash2: the slot's draft logits do not fit"; return false; }
    vram_ += count * sizeof(float);
    bound_ = true;
    set_max_drafts(max_drafts);
    return prepare(slot_taps_, err, ndraft_ + 1);
} catch (const std::exception& e) {
    err = std::string("dflash2 slot bind: ") + e.what();
    return false;
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& source, std::string& err) try {
    const OnDevice on_device(device_);
    // Callers transfer state between a drafter and a clone after all work on both has finished.
    if (!source.flush_slot_context(err)) return false;
    held_rows_ = 0;
    update_end_ = -1;
    const size_t bytes = (size_t) kRing * (size_t) NKV_ * (size_t) HD_ * sizeof(float);
    for (int l = 0; l < L_; ++l) {
        cs_->memcpy(kring_[l], source.kring_[l], bytes);
        cs_->memcpy(vring_[l], source.vring_[l], bytes);
    }
    cs_->memcpy(tag_, source.tag_, sizeof(slot_pos_));
    cs_->wait_and_throw();
    std::copy_n(source.slot_pos_, kRing, slot_pos_);
    cur_ = source.cur_;   // the log chunks are copy-on-write
    epoch_ = source.epoch_;
    ring_hi_ = source.ring_hi_;
    have_ctx_ = source.have_ctx_;
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2 slot state: ") + e.what();
    return false;
}

void Dflash2Drafter::remember_parked(const Dflash2Drafter& source) {
    stash_push(Lineage(source.cur_));
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) try {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        dvocab_ = sycl::malloc_device<int32_t>(vocab.size(), *cs_);
        if (dvocab_ == nullptr) { err = "dflash2: draft vocabulary"; return false; }
        vram_ += vocab.size() * 4;
        cs_->memcpy(dvocab_, vocab.data(), vocab.size() * 4).wait();
    }
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
    if (!logits_) logits_ = sycl::malloc_device<float>((size_t) kDrafts * (size_t) n_dvocab_, *cs_);
    if (logits_ == nullptr) { err = "dflash2: the draft logits do not fit"; return false; }
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    bound_ = true;
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2: ") + e.what();
    return false;
}

uint8_t* Dflash2Drafter::gather_draft_head(const void* head_w, int head_type, int64_t row_bytes, const int32_t* ids_dev, int64_t n, sycl::queue* cs, std::string& err) {
    if (head_type == 14 && kernels::native_q6_k_is_planar(head_w)) {
        // STRATA_Q6_PLANAR: the output head is stored as 16-byte-aligned planes (native_head.cpp), so its rows cannot be gathered as GGUF rows; the subset is
        // gathered from the planes and stays planar, as the MTP draft head's is (mtp.cpp).  Gathered as rows it is garbage: every draft is rejected (#5286).
        void* pd = kernels::native_q6_k_planar_gather(head_w, (int) (row_bytes / 210) * 256, ids_dev, n, "DFlash2 draft head");
        if (pd == nullptr) {
            err = "dflash2: no room for the draft head's planar copy (a Q6_K output head); STRATA_Q6_PLANAR=0 starts the engine with the GGUF layout";
            return nullptr;
        }
        return (uint8_t*) pd;
    }
    uint8_t* out = sycl::malloc_device<uint8_t>((size_t) (n * row_bytes), *cs);
    if (out == nullptr) {
        err = "dflash2: the draft vocabulary's head rows do not fit";
        return nullptr;
    }
    kernels::gather_rows((const uint8_t*) head_w, row_bytes, ids_dev, n, out, cs);
    cs->wait();
    return out;
}

bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err) try {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, sycl::queue* cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    std::vector<int32_t> vocab;
    if (!vocab_file.empty()) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long size = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (size >= 4 && size % 4 == 0) {
                vocab.resize((size_t) size / 4);
                if (std::fread(vocab.data(), 4, vocab.size(), vf) != vocab.size()) vocab.clear();
            }
            std::fclose(vf);
        }
    }
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    if (!vocab.empty()) {
        int32_t* dv = sycl::malloc_device<int32_t>(vocab.size(), *cs_);
        if (dv == nullptr) {
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        cs_->memcpy(dv, vocab.data(), vocab.size() * 4).wait();
        dhead_ = gather_draft_head(hw, head->type(), row_bytes, dv, (int64_t) vocab.size(), cs_, err);
        sycl::free(dv, *cs_);
        if (dhead_ == nullptr) return false;
        vram_ += (uint64_t) ((int64_t) vocab.size() * row_bytes);
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    }
    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;
    std::fprintf(stderr, "strata dflash2: %lld-token draft head (%.1f MiB), drafter %.0f MiB of VRAM (Q4_0 weights, %s)\n", (long long) n_dvocab_,
                 (double) (n_dvocab_ * row_bytes) / 1048576.0, (double) vram_ / 1048576.0,
                 cb_q4_ ? "selector codebooks: Q4_0 rows" : "selector codebooks: bf16 rows");
    std::fprintf(stderr, "strata dflash2: %s block attention\n", causal_ ? "causal" : "noncausal");
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2: ") + e.what();
    return false;
}

void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs,
                         int ncols, const uint8_t* xq, const float* xd, sycl::queue* queue) {
    kernels::Df2Mat mats[3];
    const void* panels[3]{};
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        panels[n] = t.panel;
        mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows, t.dtype == "q4_0"};
        if (n == 0) n_in = (int) t.cols;
        ++n;
    }
    if (!q4_panels_ || !kernels::df2_q4_panel_gemm(mats, panels, n, xq, xd, n_in, ncols, queue ? queue : cs_))
        kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, queue ? queue : cs_);
}

void Dflash2Drafter::stage(int n_ctx, int64_t pos0, int block_n, int64_t block_s, int32_t anchor, sycl::queue* queue) {
    for (int i = 0; i < 8; ++i) {
        h_meta_[i] = (int32_t) (pos0 + std::min(i, std::max(n_ctx, 1) - 1));
        h_meta_[8 + i] = (int32_t) (block_s + i);
    }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) block_s;
    h_meta_[18] = epoch_;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    (void) block_n;
    kernels::df2_rope_table_cpu(h_meta_, 16, theta_, reinterpret_cast<float*>(h_meta_ + kMetaInts));
    (queue ? queue : cs_)->memcpy(d_meta_, h_meta_, kMetaBytes);
}

bool Dflash2Drafter::record_context(const float* taps, int n, std::string& err, sycl::queue* queue) {
    using namespace kernels;
    if (!queue) queue = cs_;
    try {
        const int tap_n = (int) taps_.size() * N_;
        df2_quant_rows(taps, tap_n, n, xqc_, xdc_, queue);
        gemm({"fc.weight"}, {fcy_}, n, xqc_, xdc_, queue);
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, queue);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return record_kv(n, xqc_, xdc_, d_meta_ + 0, err, queue);
}

// The part of a context update after the activations are quantized: per layer the keys and values (projection, k-norm, rope, ring write).  Also what a ring
// rebuild runs over logged rows: `xq` / `xd` are then the log's codes and scales, `pos` the rows' positions (device), rt_ctx_ their rope table.
bool Dflash2Drafter::record_kv(int n, const uint8_t* xq, const float* xd, const int32_t* pos,
                              std::string& err, sycl::queue* queue) {
    using namespace kernels;
    if (!queue) queue = cs_;
    try {
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, xq, xd, queue);
            df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, kring_[l], vring_[l], kRing, n, NKV_, eps_,
                        queue, tag_, d_meta_ + 18);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

void Dflash2Drafter::project_slots(std::span<Dflash2Drafter*> slots, std::initializer_list<Projection> projections,
                                  int columns) {
    using namespace kernels;
    Df2Mat mats[3];
    const void* panels[3]{};
    Df2BatchOutput outputs[3];
    Df2BatchInput activations{};
    for (size_t i = 0; i < slots.size(); ++i) {
        activations.codes[i] = slots[i]->xqp_;
        activations.scales[i] = slots[i]->xdp_;
    }
    int n = 0, n_in = 0;
    for (auto [name, member] : projections) {
        const Tensor& weight = find(name);
        panels[n] = weight.panel;
        mats[n] = {blob_ + weight.off, slots[0]->*member, (int) weight.rows, weight.dtype == "q4_0"};
        for (size_t i = 1; i < slots.size(); ++i) outputs[n].slots[i] = slots[i]->*member;
        if (n++ == 0) n_in = (int) weight.cols;
    }
    if (slots.size() > 1)
        df2_gemm_batch(mats, outputs, n, activations, slots.size(), columns, n_in, cs_);
    else if (!q4_panels_ || !df2_q4_panel_gemm(mats, panels, n, activations.codes[0], activations.scales[0],
                                                n_in, columns, cs_))
        df2_gemm(mats, n, activations.codes[0], activations.scales[0], n_in, columns, cs_);
}

bool Dflash2Drafter::record_block(int drafts, std::string& err, bool defer_head) {
    Dflash2Drafter* slot = this;
    return record_blocks(std::span(&slot, 1), std::span(&drafts, 1), defer_head, err);
}

bool Dflash2Drafter::record_blocks(std::span<Dflash2Drafter*> slots, std::span<const int> drafts,
                                  bool defer_head, std::string& err) {
    using namespace kernels;
    try {
        // Causal attention and convolution only read earlier rows. No proposal
        // uses a row beyond the anchor plus the number of requested drafts.
        const bool short_block = slots.size() >= 3 && causal_ && df2_short_block_supported() &&
                                 *std::max_element(drafts.begin(), drafts.end()) <= 3;
        const int B = short_block ? 4 : kRows;
        const int cstride = conv_stride();
        const int chalf = cstride / 2;
        const bool hint_mlp = slots.size() == 1 && q4_panels_ && B == 8 && N_ == 2048 && I_ == 6144 &&
                              group_ == 16 && qwen4_bmg::is_battlemage(cs_->get_device());
        auto each = [&](auto&& step) {
            for (size_t i = 0; i < slots.size(); ++i) step(*slots[i], drafts[i]);
        };
        auto project = [&](std::initializer_list<Projection> outputs) { project_slots(slots, outputs, B); };
        each([&](Dflash2Drafter& d, int) {
            d.embed_(d.d_meta_ + 24, B, d.h_, cs_);
            df2_rms_quant(d.h_, f32("layers.0.input_layernorm.weight"), d.xn_, B, N_, eps_, d.xqp_, d.xdp_, cs_);
        });
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            const std::string dp = p + "mlp.down_proj.weight";
            project({{akp.c_str(), &Dflash2Drafter::dyn_}});
            each([&](Dflash2Drafter& d, int) {
                df2_conv_quant(d.xn_, d.dyn_, cstride, base_a, B, N_, group_, d.xqp_, d.xdp_, cs_);
            });
            project({{qp.c_str(), &Dflash2Drafter::q_}, {kp.c_str(), &Dflash2Drafter::k_}, {vp.c_str(), &Dflash2Drafter::v_}});
            const float* q_norm = f32(p + "self_attn.q_norm.weight");
            const float* k_norm = f32(p + "self_attn.k_norm.weight");
            each([&](Dflash2Drafter& d, int) {
                df2_norm_rope_qk(d.q_, d.k_, q_norm, k_norm, d.rt_blk_, d.qn_, d.kblk_, B, NH_, NKV_, eps_, cs_);
                if (short_block) {
                    df2_short_block_attention(d.qn_, d.kring_[l], d.vring_[l], d.kblk_, d.v_, d.d_meta_ + 17,
                                              kRing, window_, NH_, NKV_, d.part_, d.xqp_, d.xdp_, cs_,
                                              d.tag_, d.d_meta_ + 18);
                    return;
                }
                if (d.greedy_graph_ && d.weight_history_ && slots.size() == 1 && !defer_head && drafts.front() == kDrafts) {
                    df2_qwen4_history(d.qn_, d.kring_[l], d.vring_[l], d.kblk_, d.v_, d.d_meta_ + 17, kRing,
                                      d.part_, d.xqp_, d.xdp_, cs_, d.tag_, d.d_meta_ + 18);
                    return;
                }
                df2_attention(d.qn_, d.kring_[l], d.vring_[l], d.kblk_, d.v_, d.d_meta_ + 17, kRing, window_,
                              NH_, NKV_, d.part_, d.xqp_, d.xdp_, cs_, d.tag_, d.d_meta_ + 18, causal_);
            });
            project({{op.c_str(), &Dflash2Drafter::o_}});
            const float* post_norm = f32(p + "post_attention_layernorm.weight");
            each([&](Dflash2Drafter& d, int) {
                df2_conv_rms_quant(d.o_, d.dyn_ + chalf, cstride, base_a + 2 * N_, d.h_, post_norm, d.xn_,
                                   B, N_, group_, eps_, d.xqp_, d.xdp_, cs_);
            });
            // Only hint the Q4 panels actually packed for this single-slot block.
            auto mlp_panel = [&](const std::string& name, int rows, int cols) -> const uint8_t* {
                if (!hint_mlp) return nullptr;
                const auto& t = find(name);
                return t.rows == rows && t.cols == cols ? t.panel : nullptr;
            };
            const auto* gate_panel = mlp_panel(gp, I_, N_);
            const auto* up_panel = mlp_panel(up, I_, N_);
            const auto* down_panel = mlp_panel(dp, N_, I_);
            project({{mkp.c_str(), &Dflash2Drafter::dyn_}});
            each([&](Dflash2Drafter& d, int) {
                if (gate_panel && up_panel)
                    df2_mlp_conv_quant(d.xn_, d.dyn_, base_m, gate_panel, up_panel, d.xqp_, d.xdp_, cs_);
                else
                    df2_conv_quant(d.xn_, d.dyn_, cstride, base_m, B, N_, group_, d.xqp_, d.xdp_, cs_);
            });
            project({{gp.c_str(), &Dflash2Drafter::gate_}, {up.c_str(), &Dflash2Drafter::up_}});
            each([&](Dflash2Drafter& d, int) {
                if (down_panel)
                    df2_mlp_swiglu_quant(d.gate_, d.up_, down_panel, d.xqp_, d.xdp_, cs_);
                else
                    df2_swiglu_quant(d.gate_, d.up_, B, I_, d.xqp_, d.xdp_, cs_);
            });
            project({{dp.c_str(), &Dflash2Drafter::mlp_}});
            const float* next_norm = f32(l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : "norm.weight");
            each([&](Dflash2Drafter& d, int) {
                df2_conv_rms_quant(d.mlp_, d.dyn_ + chalf, cstride, base_m + 2 * N_, d.h_, next_norm,
                                   l + 1 < L_ ? d.xn_ : d.fn_, B, N_, group_, eps_, d.xqp_, d.xdp_, cs_);
            });
        }
        each([&](Dflash2Drafter& d, int n) {
            native_quantize_q8_1(d.fn_ + N_, d.xq_, N_, n, cs_);
            df2_quant_rows(d.fn_ + N_, N_, n, d.xqp_, d.xdp_, cs_);
            d.gemm({"candidate_selector.hidden_projection.weight"}, {d.hsel_}, n, d.xqp_, d.xdp_, cs_);
        });
        if (slots.size() > 1) {
            project_batch_head(slots, drafts);
        } else if (!defer_head) {
            const int rows = drafts.front();
            static_assert(kDrafts == qwen4_draft_head::rows && kDf2TopBlocks * kDf2TopK == qwen4_draft_head::finalists);
            const bool ready = greedy_graph_ && screen_ && rows == kDrafts &&
                qwen4_draft_head::project(*cs_, head_w_, int(n_dvocab_), screen_, xq_, dvocab_, topscratch_, topval_, toptok_);
            if (!ready) native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, rows, cs_);
            select_draft(ready ? nullptr : logits_, rows);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

void Dflash2Drafter::configure_qwen4(bool resident, bool allow_tree) {
    if (!resident || !cs_ || !causal_ || N_ != 2048 || NH_ != 16 || NKV_ != 2 || HD_ != 128 ||
        L_ != 5 || taps_.size() != 5 || !qwen4_bmg::verify(cs_->get_device())) return;
    use_panels_ = true;
    if (const auto* setting = std::getenv("STRATA_SYCL_QWEN4_DF2_WINDOW"); setting && *setting) {
        char* end = nullptr;
        const long limit = std::strtol(setting, &end, 10);
        if (end && !*end && limit >= 64 && limit < window_) prompt_window_ = window_ = int(limit);
    }
    if (!allow_tree || cb_q4_) return;
    if (const char* cut = std::getenv("STRATA_SYCL_QWEN4_DF2_TREE_CUT"); cut && *cut) {
        char* end = nullptr;
        const float v = std::strtof(cut, &end);
        if (end && !*end && v >= 0.f && v <= 1.f) tree_cut_ = v;
    }
    const char* history = std::getenv("STRATA_SYCL_QWEN4_DF2_HISTORY");
    weight_history_ = history && history[0] == '1' && device_tree_enabled() && window_ == 256;
}

Dflash2Drafter::Proposal Dflash2Drafter::tree_plan() const {
    static_assert(kRows == kernels::df2_tree::max_rows);
    Proposal plan;
    plan.count = std::clamp(h_out_[kernels::df2_tree::count], 1, int(kRows));
    std::copy_n(h_out_ + kernels::df2_tree::tokens, plan.count, plan.tokens);
    std::copy_n(h_out_ + kernels::df2_tree::parents, plan.count, plan.parent);
    return plan;
}

void Dflash2Drafter::select_draft(const float* logits, int drafts, sycl::queue* queue) {
    if (!queue) queue = cs_;
    // A screened graph has already filled the top-16 scores and token IDs.
    if (logits) kernels::df2_topk(logits, (int) n_dvocab_, dvocab_, drafts, topscratch_, topval_, toptok_, queue);
    const auto* pred = reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off);
    const auto* succ = reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off);
    if (device_tree_enabled() && !cb_q4_ && rank_ == 256 && drafts > 0 && drafts <= kDrafts &&
        queue->is_in_order() && qwen4_bmg::is_battlemage(queue->get_device())) {
        namespace paths = kernels::draft_paths;
        // Both selection paths have finished with the top-k scratch on this queue.
        static_assert(kDrafts + 1 == kernels::df2_tree::max_rows);
        static_assert(paths::work_bytes <= kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2 * sizeof(uint32_t));
        auto* edges = reinterpret_cast<paths::Options*>(topscratch_);
        paths::links(queue, hsel_, topval_, toptok_, pred, succ, drafts, d_meta_ + 16, edges);
        paths::walk(queue, edges, toptok_, d_meta_ + 16, drafts, d_out_, tree_cut_);
        return;
    }
    kernels::df2_select(hsel_, topval_, toptok_, pred, succ, rank_, drafts, d_meta_ + 16, d_out_,
                        reinterpret_cast<float*>(d_out_) + 16, queue, cb_q4_);
    if (device_tree_enabled())
        kernels::df2_device_tree(hsel_, topval_, toptok_, pred, succ, rank_, drafts, d_meta_ + 16, d_out_, queue, tree_cut_);
}

// Only the optional single-card Qwen4 tree uses this copy. All other
// requests share the original projection and its existing graph cache.
void Dflash2Drafter::prepare_screen() {
#if defined(STRATA_XMX_SG16)
    namespace screen = kernels::qwen4_draft_head;
    const char* setting = std::getenv("STRATA_SYCL_QWEN4_DF2_HEAD");
    if (!setting || setting[0] != '1' || screen_ || !device_tree_enabled() || !use_panels_ || shared_weights_ ||
        ndraft_ != screen::rows || !dhead_ || !dvocab_ || head_type_ != 14 || N_ != screen::width ||
        !screen::supported(n_dvocab_) || !screen::fits(device_free_bytes(), n_dvocab_))
        return;
    const size_t bytes = screen::bytes(n_dvocab_);
    uint8_t* storage = nullptr;
    try {
        storage = sycl::aligned_alloc_device<uint8_t>(128, bytes, *cs_);
    } catch (const sycl::exception& e) {
        if (e.code() != sycl::errc::memory_allocation) throw;
    }
    if (!storage) return;
    try {
        if (!screen::prepare(*cs_, head_w_, int(n_dvocab_), storage)) {
            sycl::free(storage, *cs_);
            return;
        }
    } catch (...) {
        sycl::free(storage, *cs_);
        throw;
    }
    screen_ = storage;
    vram_ += bytes;
    std::fprintf(stderr, "strata dflash2: Qwen4 two-bit draft screening, %d Q6_K finalists per row (%.1f MiB)\n",
                 screen::finalists, double(bytes) / (1024 * 1024));
#endif
}

dpct::experimental::command_graph_exec_ptr& Dflash2Drafter::draft_graph(int drafts, int n, bool defer_head) {
    if (defer_head) return exec_without_head_[drafts][n];
    if (greedy_graph_ && drafts == kDrafts) return exec_greedy_[n];
    return exec_[drafts][n];
}

bool Dflash2Drafter::capture(int n, const float* taps, int drafts, std::string& err, bool defer_head) {
    auto& graph = draft_graph(drafts, n, defer_head);
    if (graph) return true;
    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_)) != 0) { err = "dflash2: begin capture"; return false; }
    bool ok = record_context(taps, n, err);
    if (ok) ok = record_block(drafts, err, defer_head);
    return finish_capture(cs_, ok, graph, err);
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = std::max(1, std::min(n, (int) kDrafts));
    if (n == ndraft_) return;
    const OnDevice on_device(device_);
    if (cs_) cs_->wait();
    for (auto& by_rows : exec_)
        for (auto& graph : by_rows) { delete graph; graph = nullptr; }
    for (auto& by_rows : exec_without_head_)
        for (auto& graph : by_rows) { delete graph; graph = nullptr; }
    clear_batch_graphs();
    for (auto& graph : exec_greedy_) { delete graph; graph = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
}

// Preserve the original tiles for short updates, graph variants and shared
// slots. Pack the eligible projections into a single optional allocation.
void Dflash2Drafter::prepare_q4_panels() {
#if defined(STRATA_XMX_SG16)
    if (!use_panels_ || q4_panels_ || shared_weights_ || !cs_->is_in_order()) return;
    if (const auto* mode = std::getenv("STRATA_DF2_GEMM4"); mode && std::atoi(mode)) return;
    auto eligible = [](const Tensor& t) {
        return t.dtype == "q4_0" && t.rows > 0 && t.rows <= 6144 && t.rows % 16 == 0 &&
               (t.cols == 2048 || t.cols == 6144 || t.cols == 10240) &&
               t.bytes == uint64_t(t.cols * t.rows / 32) * 18;
    };
    size_t bytes = 0;
    for (const auto& t : tensors_)
        if (eligible(t)) bytes += t.bytes;
    if (bytes == 0) return;
    q4_panels_ = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, bytes, *cs_));
    if (!q4_panels_) return;
    vram_ += bytes;
    auto* next = q4_panels_;
    for (auto& t : tensors_) {
        if (!eligible(t)) continue;
        kernels::df2_q4_panel(blob_ + t.off, next, int(t.cols), int(t.rows), cs_);
        t.panel = next;
        next += t.bytes;
    }
    cs_->wait_and_throw();
    std::fprintf(stderr, "strata dflash2: Qwen4 XMX Q4_0 projections (%.1f MiB)\n", double(bytes) / (1 << 20));
#endif
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err, int max_rows) try {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    const OnDevice on_device(device_);
    prepare_q4_panels();
    prepare_screen();
    const Clock::time_point t0 = Clock::now();
    for (int n = 1; n <= max_rows; ++n)
        if (!capture(n, taps, ndraft_, err)) return false;
    cs_->wait();
    graph_taps_ = taps;
    ms_capture = ms_since(t0);
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2: ") + e.what();
    return false;
}

// ---- ring log -----------------------------------------------------------------------------------------------------------------------------------------
bool Dflash2Drafter::Lineage::logged(int64_t pos) const {
    const size_t c = (size_t) (pos / kLogChunk);
    return pos >= 0 && c < chunks.size() && chunks[c] && chunks[c]->ok[(size_t) (pos % kLogChunk)] != 0;
}

uint64_t Dflash2Drafter::Lineage::bytes() const {
    uint64_t b = (uint64_t) hist.capacity() * 4;
    for (const auto& c : chunks)
        if (c) b += c->q.size() + c->d.size() * 4 + c->ok.size();
    return b;
}

Dflash2Drafter::LogChunk& Dflash2Drafter::Lineage::writable(size_t chunk, int n_embd) {
    if (chunks.size() <= chunk) chunks.resize(chunk + 1);
    if (!chunks[chunk]) {
        auto c = std::make_shared<LogChunk>();
        c->q.assign((size_t) kLogChunk * (size_t) n_embd, 0);
        c->d.assign((size_t) kLogChunk * (size_t) (n_embd / 32), 0.0f);
        c->ok.assign((size_t) kLogChunk, 0);
        chunks[chunk] = std::move(c);
    } else if (chunks[chunk].use_count() > 1) {
        chunks[chunk] = std::make_shared<LogChunk>(*chunks[chunk]);   // copy on write: a stashed copy keeps the old rows
    }
    return *chunks[chunk];
}

void Dflash2Drafter::Lineage::truncate(int64_t keep, int n_embd) {
    keep = std::max<int64_t>(0, keep);
    const size_t c0 = (size_t) (keep / kLogChunk);
    for (size_t c = c0 + 1; c < chunks.size(); ++c) chunks[c].reset();
    if (chunks.size() > c0 + 1) chunks.resize(c0 + 1);
    if (c0 < chunks.size() && chunks[c0]) {
        if (keep % kLogChunk == 0) {
            chunks[c0].reset();
        } else {
            LogChunk& ch = writable(c0, n_embd);
            for (int i = (int) (keep % kLogChunk); i < kLogChunk; ++i) ch.ok[(size_t) i] = 0;
        }
    }
}

uint64_t Dflash2Drafter::ring_log_bytes() const { return cur_.bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const {
    uint64_t b = 0;
    for (const Lineage& l : stash_) b += l.bytes();
    return b;
}

void Dflash2Drafter::reset() {
    have_ctx_ = 0;
    held_rows_ = 0;
    update_end_ = -1;
    cur_ = Lineage{};
    stash_.clear();
    invalidate_ring();
}

void Dflash2Drafter::invalidate_ring() {
    ++epoch_;
    ring_hi_ = 0;
    for (int64_t& t : slot_pos_) t = -1;
}

void Dflash2Drafter::stash_push(Lineage&& l) {
    if (!log_on_ || stash_budget_ == 0 || l.hist.size() < 128 || l.chunks.empty()) return;
    stash_.push_back(std::move(l));
    ++ring_stats.stash_stores;
    uint64_t total = ring_stash_bytes();
    while (!stash_.empty() && total > stash_budget_) {
        total -= std::min(total, stash_.front().bytes());
        stash_.pop_front();
        ++ring_stats.stash_evictions;
    }
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    pend_pos0_ = pos0;
    pend_n_ = n;
    for (int i = 0; i < n; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + i);
}

// The update's quantized rows are still in xqc_ / xdc_ when its queue has run (nothing writes them afterwards): copy them to the host behind the update.
void Dflash2Drafter::log_fetch(int n, sycl::queue* queue) {
    if (!log_on_ || pend_pos0_ < 0) return;
    if (!queue) queue = cs_;
    queue->memcpy(h_logq_, xqc_, (size_t) n * N_);
    queue->memcpy(h_logd_, xdc_, (size_t) n * (N_ / 32) * 4);
}

void Dflash2Drafter::log_flush() {
    if (!log_on_ || pend_pos0_ < 0) return;
    const size_t nq = (size_t) N_, nd = (size_t) (N_ / 32);
    for (int i = 0; i < pend_n_; ++i) {
        const int64_t pos = pend_pos0_ + i;
        LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
        const size_t r = (size_t) (pos % kLogChunk);
        std::memcpy(&ch.q[r * nq], h_logq_ + (size_t) i * nq, nq);
        std::memcpy(&ch.d[r * nd], h_logd_ + (size_t) i * nd, nd * sizeof(float));
        ch.ok[r] = 1;
    }
    pend_pos0_ = -1;
}

bool Dflash2Drafter::rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err) try {
    *rebuilt = 0;
    *missing = 0;
    std::vector<int32_t> pos;
    for (int64_t p = lo; p < hi; ++p) {
        if (slot_pos_[(size_t) (p % kRing)] == (((int64_t) epoch_ << 32) | p)) continue;   // the ring already holds this row
        if (cur_.logged(p)) pos.push_back((int32_t) p);
        else {
            if (++*missing <= 8 && std::getenv("STRATA_DF2_RING_STATS") != nullptr) std::fprintf(stderr, "strata dflash2 ring: position %lld was never logged (hist %zu)\n", (long long) p, cur_.hist.size());
        }
    }
    if (pos.empty()) return true;
    const OnDevice on_device(device_);
    const size_t rows = pos.size();
    const size_t nq = (size_t) N_, nd = (size_t) (N_ / 32);
    std::vector<int8_t> q(rows * nq);
    std::vector<float> d(rows * nd);
    std::vector<float> tab(rows * 128);   // the rope tables of the rows, two floats [64] each, computed on the host (no device FP64)
    for (size_t i = 0; i < rows; ++i) {
        const int64_t p = pos[i];
        const LogChunk& ch = *cur_.chunks[(size_t) (p / kLogChunk)];
        const size_t r = (size_t) (p % kLogChunk);
        std::memcpy(&q[i * nq], &ch.q[r * nq], nq);
        std::memcpy(&d[i * nd], &ch.d[r * nd], nd * sizeof(float));
    }
    for (size_t r0 = 0; r0 < rows; r0 += kRows)
        kernels::df2_rope_table_cpu(pos.data() + r0, (int) std::min<size_t>(kRows, rows - r0), theta_, tab.data() + r0 * 128);
    h_meta_[18] = epoch_;
    cs_->memcpy(d_meta_, h_meta_, kMetaInts * 4);
    cs_->memcpy(rb_q_, q.data(), q.size());
    cs_->memcpy(rb_d_, d.data(), d.size() * sizeof(float));
    cs_->memcpy(rb_pos_, pos.data(), rows * sizeof(int32_t));
    bool ok = true;
    for (size_t r0 = 0; ok && r0 < rows; r0 += kRows) {
        const int m = (int) std::min<size_t>(kRows, rows - r0);
        cs_->memcpy(rt_ctx_, tab.data() + r0 * 128, (size_t) m * 128 * 4);   // this batch's table before its kernels (an in-order queue)
        ok = record_kv(m, rb_q_ + r0 * nq, rb_d_ + r0 * nd, rb_pos_ + r0, err);
    }
    cs_->wait();   // (the host vectors die with this scope)
    if (!ok) return false;
    for (int32_t p : pos) slot_pos_[(size_t) (p % kRing)] = ((int64_t) epoch_ << 32) | p;
    *rebuilt = (int64_t) rows;
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2: ring rebuild: ") + e.what();
    return false;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    resume = std::max<int64_t>(0, std::min(resume, n));
    if (cold) *cold = false;
    ++ring_stats.requests;
    last_rebuilt = last_missing = 0;
    last_ms = 0;
    last_swapped = false;
    std::string err;
    const Clock::time_point t0 = Clock::now();
    auto lcp_of = [&](const std::vector<int32_t>& h) {
        int64_t l = 0;
        const int64_t lim = std::min<int64_t>((int64_t) h.size(), resume);
        while (l < lim && h[(size_t) l] == ids[l]) ++l;
        return l;
    };
    if (!log_on_) {   // the pre-log rule: a history that does not cover the resumed prefix starts the ring over
        const int64_t lcp = lcp_of(cur_.hist);
        const bool stale = ring_hi_ > lcp && lcp < resume;
        if (stale) { ++epoch_; ring_hi_ = 0; }
        if (cold) *cold = stale;
        cur_.hist.assign(ids, ids + resume);
        return true;
    }
    bool covered = lcp_of(cur_.hist) >= resume;
    bool swapped = false;
    if (!covered) {   // a parked lineage may be the one this request resumes
        for (size_t i = stash_.size(); i-- > 0;) {
            if (lcp_of(stash_[i].hist) < resume) continue;
            Lineage got = std::move(stash_[i]);
            stash_.erase(stash_.begin() + (std::ptrdiff_t) i);
            stash_push(std::move(cur_));
            cur_ = std::move(got);
            invalidate_ring();
            covered = swapped = true;
            ++ring_stats.stash_hits;
            break;
        }
    }
    if (!covered) {   // another conversation: the live lineage is parked, this one starts empty
        stash_push(std::move(cur_));
        cur_ = Lineage{};
        invalidate_ring();
        ++ring_stats.cold_starts;
    } else if ((int64_t) cur_.hist.size() >= resume + 128) {
        // the rows past `resume` are about to be rewritten (a rewound or branching request): keep the old branch as it is, sharing the log's chunks
        Lineage copy;
        copy.hist = cur_.hist;
        copy.chunks = cur_.chunks;
        stash_push(std::move(copy));
    }
    if ((int64_t) cur_.hist.size() > resume) { cur_.hist.resize((size_t) resume); cur_.truncate(resume, N_); }
    if (!covered) cur_.hist.assign(ids, ids + resume);
    // the window the first draft reads, below `resume` (the prompt's own taps cover [resume, n)): every slot that does not hold its row is rebuilt from the log
    int64_t rebuilt = 0, missing = 0;
    const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;
    if (hi > lo) {
        if (!rebuild(lo, hi, &rebuilt, &missing, err)) {
            std::fprintf(stderr, "strata dflash2: %s: the ring starts over for this request\n", err.c_str());
            invalidate_ring();
            missing = hi - lo;
            rebuilt = 0;
        }
    }
    static const bool verbose = std::getenv("STRATA_DF2_RING_STATS") != nullptr;
    if (verbose)
        std::fprintf(stderr, "strata dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) resume, (long long) n, (double) cur_.bytes() / 1048576.0, (long long) cur_.hist.size(), stash_.size(),
                     (double) ring_stash_bytes() / 1048576.0, (long long) rebuilt, (long long) missing, ms_since(t0), swapped ? " (swapped in)" : "");
    ring_stats.rows_rebuilt += rebuilt;
    ring_stats.rows_missing += missing;
    if (rebuilt > 0) ++ring_stats.rebuilds;
    const double ms = ms_since(t0);
    if (rebuilt > 0) ring_stats.ms_rebuild += ms;
    if (swapped) ring_stats.ms_swap += ms;
    if (cold) *cold = missing > 0;
    last_rebuilt = rebuilt;
    last_missing = missing;
    last_ms = ms;
    last_swapped = swapped;
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    if (pos0 < 0) return;
    if ((int64_t) cur_.hist.size() > pos0) { cur_.hist.resize((size_t) pos0); if (log_on_) cur_.truncate(pos0, N_); }
    if ((int64_t) cur_.hist.size() < pos0) return;   // a gap: the history stops being a prefix, so it stays where it is (the next begin_request starts over)
    cur_.hist.insert(cur_.hist.end(), toks, toks + n);
}

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) try {
    const OnDevice on_device(device_);
    const size_t per = (size_t) kRing * NKV_ * HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    cs_->wait();
    for (int l = 0; l < L_; ++l) {
        cs_->memcpy(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4);
        cs_->memcpy(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4);
    }
    cs_->memcpy(tags.data(), tag_, (size_t) kRing * 8);
    cs_->wait();
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2: debug ring: ") + e.what();
    return false;
}

// Group the independent prompt rows on the same in-order queue. Keep the
// decode graph on its fixed eight-row buffers, including its captured log copies.
bool Dflash2Drafter::prompt_context(const float* taps, int rows, int64_t pos0, std::string& err) {
    using namespace kernels;
    constexpr int width = 2048, tap_width = 5 * width, kv = 2 * 128;
    constexpr size_t scratch = size_t(kRing + kRows) * width;
    static_assert(kPromptRows * (tap_width + (width + 2 * kv + 128) * sizeof(float)) <= scratch);
    static_assert(kPromptRows * tap_width / 32 <= scratch / 32);
    auto* hidden = reinterpret_cast<float*>(rb_q_ + kPromptRows * tap_width);
    auto* keys = hidden + kPromptRows * width;
    auto* values = keys + kPromptRows * kv;
    auto* table = values + kPromptRows * kv;
    auto* pos = h_meta_ + kMetaBytes / sizeof(int32_t);
    auto* rope = reinterpret_cast<float*>(pos + kPromptRows);
    for (int i = 0; i < rows; ++i) pos[i] = int32_t(pos0 + i);
    df2_rope_table_cpu(pos, rows, theta_, rope);
    h_meta_[18] = epoch_;
    cs_->memcpy(d_meta_ + 18, h_meta_ + 18, sizeof(int32_t));
    cs_->memcpy(rb_pos_, pos, rows * sizeof(int32_t));
    cs_->memcpy(table, rope, size_t(rows) * 128 * sizeof(float));

    update_end_ = pos0 + rows;
    log_stage(pos0, rows);
    df2_quant_rows(taps, tap_width, rows, rb_q_, rb_d_, cs_);
    gemm({"fc.weight"}, {hidden}, rows, rb_q_, rb_d_);
    df2_rms_quant(hidden, f32("hidden_norm.weight"), nullptr, rows, width, eps_, rb_q_, rb_d_, cs_);
    for (int l = 0; l < L_; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".self_attn.";
        const std::string kp = p + "k_proj.weight", vp = p + "v_proj.weight";
        gemm({kp.c_str(), vp.c_str()}, {keys, values}, rows, rb_q_, rb_d_);
        df2_kv_ring(keys, values, f32(p + "k_norm.weight"), rb_pos_, table, kring_[l], vring_[l],
                    kRing, rows, NKV_, eps_, cs_, tag_, d_meta_ + 18);
    }
    if (log_on_) {
        cs_->memcpy(h_logq_, rb_q_, size_t(rows) * width);
        cs_->memcpy(h_logd_, rb_d_, size_t(rows) * (width / 32) * sizeof(float));
    }
    return finish_context(err);
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) try {
    const size_t tap_n = taps_.size() * (size_t) N_;
    int64_t r0 = 0;
    if (prompt_tiles_ && n >= 2 * kRows) {
        const OnDevice on_device(device_);
        for (; r0 < n; r0 += kPromptRows) {
            const int rows = int(std::min<int64_t>(kPromptRows, n - r0));
            if (!prompt_context(taps + size_t(r0) * tap_n, rows, pos0 + r0, err)) return false;
        }
        return true;
    }
    for (; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        if (!enqueue_context(taps + (size_t) r0 * tap_n, m, pos0 + r0, err) ||
            !finish_context(err)) return false;
    }
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2: ") + e.what();
    return false;
}

bool Dflash2Drafter::enqueue_context(const float* taps, int rows, int64_t pos0, std::string& err) try {
    const OnDevice on_device(device_);
    update_end_ = pos0 + rows;
    stage(rows, pos0, 0, update_end_, 0);
    log_stage(pos0, rows);
    if (!record_context(taps, rows, err)) return false;
    log_fetch(rows);
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2 context: ") + e.what();
    return false;
}

bool Dflash2Drafter::finish_context(std::string& err) try {
    if (batch_round_done_) {
        batch_round_done_->wait_and_throw();
        batch_round_done_.reset();
    }
    cs_->wait_and_throw();
    log_flush();
    have_ctx_ = std::max(have_ctx_, update_end_);
    ring_hi_ = std::max(ring_hi_, update_end_);
    update_end_ = -1;
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2 context: ") + e.what();
    return false;
}

bool Dflash2Drafter::flush_slot_context(std::string& err) {
    if (held_rows_ == 0) return true;
    if (!enqueue_context(slot_taps_, held_rows_, held_pos0_, err) || !finish_context(err)) return false;
    held_rows_ = 0;
    return true;
}

bool Dflash2Drafter::enqueue_slot_context(const float* taps, int rows, int64_t pos0, bool defer, std::string& err) try {
    if (!defer && held_rows_ == 0) return enqueue_context(taps, rows, pos0, err);
    if (held_rows_ > 0 && (pos0 != held_pos0_ + held_rows_ || held_rows_ + rows > kRows) &&
        !flush_slot_context(err)) return false;
    const size_t stride = taps_.size() * (size_t) N_;
    if (held_rows_ == 0) held_pos0_ = pos0;
    cs_->memcpy(slot_taps_ + held_rows_ * stride, taps, (size_t) rows * stride * sizeof(float));
    held_rows_ += rows;
    if (defer && held_rows_ < kRows) return true;
    if (!enqueue_context(slot_taps_, held_rows_, held_pos0_, err)) return false;
    held_rows_ = 0;
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2 slot context: ") + e.what();
    return false;
}

bool Dflash2Drafter::enqueue_draft(const float* taps, int n_new, int64_t pos0, int32_t anchor,
                                 std::string& err, int drafts, bool defer_head) try {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2: draft rows out of range"; return false; }
    if (drafts == 0) drafts = ndraft_;
    if (drafts < 1 || drafts > kDrafts) { err = "dflash2: proposal count out of range"; return false; }
    const OnDevice on_device(device_);
    draft_started_ = Clock::now();
    if (graph_taps_ != nullptr && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; return false; }
    auto& graph = draft_graph(drafts, n_new, defer_head);
    if (!graph) {
        if (!capture(n_new, taps, drafts, err, defer_head)) return false;
        graph_taps_ = taps;
    }
    update_end_ = pos0 + n_new;
    stage(n_new, pos0, kRows, update_end_, anchor);
    log_stage(pos0, n_new);
    cs_->ext_oneapi_graph(*graph);
    if (!defer_head) cs_->memcpy(h_out_, d_out_, 64 * 4);
    log_fetch(n_new);
    pending_drafts_ = drafts;
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2 draft: ") + e.what();
    return false;
}

bool Dflash2Drafter::enqueue_slot(const float* taps, int rows, int64_t pos0, int32_t anchor,
                                std::string& err, int drafts, bool defer_head) try {
    if (rows < 1 || rows > kRows) { err = "dflash2: slot tap rows out of range"; return false; }
    if (!flush_slot_context(err)) return false;
    cs_->memcpy(slot_taps_, taps, (size_t) rows * taps_.size() * (size_t) N_ * sizeof(float));
    return enqueue_draft(slot_taps_, rows, pos0, anchor, err, drafts, defer_head);
} catch (const std::exception& e) {
    err = std::string("dflash2 slot taps: ") + e.what();
    return false;
}

bool Dflash2Drafter::prepare_batch_head(std::string& err) {
    if (!bound_) { err = "dflash2: batch head needs bound weights"; return false; }
    const OnDevice on_device(device_);
    try {
        const int columns = std::min(kBatchDrafts, kernels::kWindowMaxT);
        batch_xq_ = sycl::malloc_device<uint8_t>(kernels::native_q8_1_bytes(N_, columns), *cs_);
        batch_logits_ = sycl::malloc_device<float>((size_t) columns * n_dvocab_, *cs_);
        if (batch_xq_ && batch_logits_) {
            vram_ += kernels::native_q8_1_bytes(N_, columns) + (size_t) columns * n_dvocab_ * sizeof(float);
            return true;
        }
        err = "dflash2: shared batch head scratch does not fit";
    } catch (const std::exception& e) {
        err = e.what();
    }
    if (batch_xq_) sycl::free(batch_xq_, *cs_);
    if (batch_logits_) sycl::free(batch_logits_, *cs_);
    batch_xq_ = nullptr;
    batch_logits_ = nullptr;
    return false;
}

bool Dflash2Drafter::valid_batch(std::span<Dflash2Drafter*> slots, std::span<const int> drafts, std::string& err) {
    if (!batch_logits_ || slots.size() < 2 || slots.size() > kBatchSlots || slots.size() != drafts.size()) {
        err = "dflash2: invalid batch draft group";
        return false;
    }
    int total = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        auto* slot = slots[i];
        if (!slot || slot == this || !slot->bound_ || slot->device_ != device_ ||
            slot->blob_ != blob_ || slot->head_w_ != head_w_ || slot->head_type_ != head_type_ ||
            slot->N_ != N_ || slot->n_dvocab_ != n_dvocab_ || drafts[i] < 1 || drafts[i] > kDrafts ||
            std::find(slots.begin(), slots.begin() + i, slot) != slots.begin() + i ||
            (slot->batch_owner_ && slot->batch_owner_ != this)) {
            err = "dflash2: incompatible batch draft slot";
            return false;
        }
        total += drafts[i];
    }
    if (total > std::min(kBatchDrafts, kernels::kWindowMaxT)) {
        err = "dflash2: batch draft head exceeds its row budget";
        return false;
    }
    return true;
}

void Dflash2Drafter::project_batch_head(std::span<Dflash2Drafter*> slots, std::span<const int> drafts) {
    const size_t row_bytes = kernels::native_q8_1_bytes(N_, 1);
    int total = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        cs_->memcpy(batch_xq_ + total * row_bytes, slots[i]->xq_, drafts[i] * row_bytes);
        total += drafts[i];
    }
    kernels::df2_batch_head_mmvq(head_type_, head_w_, batch_xq_, batch_logits_, N_, (int)n_dvocab_, total, cs_);
    int first = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        slots[i]->select_draft(batch_logits_ + (size_t) first * n_dvocab_, drafts[i], cs_);
        first += drafts[i];
    }
}

void Dflash2Drafter::finish_batch_on_queue(std::span<Dflash2Drafter*> slots) {
    for (auto* slot : slots) cs_->memcpy(slot->h_out_, slot->d_out_, 64 * 4);
    const auto done = cs_->ext_oneapi_submit_barrier();
    for (auto* slot : slots) slot->batch_round_done_ = done;
}

bool Dflash2Drafter::enqueue_batch_head(std::span<Dflash2Drafter*> slots, std::string& err) try {
    std::array<int, kBatchSlots> counts{};
    if (slots.size() > counts.size()) { err = "dflash2: too many slots for the batch head"; return false; }
    for (size_t i = 0; i < slots.size(); ++i) counts[i] = slots[i] ? slots[i]->pending_drafts_ : 0;
    const auto drafts = std::span(counts).first(slots.size());
    if (!valid_batch(slots, drafts, err)) return false;
    const OnDevice on_device(device_);
    std::vector<sycl::event> ready;
    ready.reserve(slots.size());
    for (auto* slot : slots) {
        slot->batch_owner_ = this;
        ready.push_back(slot->cs_->ext_oneapi_submit_barrier());
    }
    cs_->ext_oneapi_submit_barrier(ready);
    project_batch_head(slots, drafts);
    finish_batch_on_queue(slots);
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2 batch head: ") + e.what();
    return false;
}

bool Dflash2Drafter::enqueue_batch(std::span<Dflash2Drafter*> slots, std::span<const SlotDraft> inputs,
                                  std::string& err) try {
    std::array<int, kBatchSlots> counts{};
    if (slots.size() != inputs.size() || slots.size() > counts.size()) {
        err = "dflash2: invalid batched draft inputs";
        return false;
    }
    BatchKey key{};
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& input = inputs[i];
        if (input.rows < 1 || input.rows > kRows) { err = "dflash2: batched tap rows out of range"; return false; }
        counts[i] = input.drafts;
        key[i] = {reinterpret_cast<std::uintptr_t>(slots[i]), input.rows, input.drafts};
    }
    const auto drafts = std::span(counts).first(slots.size());
    if (!valid_batch(slots, drafts, err)) return false;
    const OnDevice on_device(device_);
    for (auto* slot : slots) if (!slot->flush_slot_context(err)) return false;
    auto cached = batch_exec_.find(key);
    if (cached == batch_exec_.end()) {
        const auto capture_started = Clock::now();
        constexpr size_t max_layouts = 32;
        if (batch_exec_.size() == max_layouts) {
            auto old = std::min_element(batch_exec_.begin(), batch_exec_.end(), [](const auto& a, const auto& b) {
                return a.second.used < b.second.used;
            });
            delete old->second.exec;
            batch_exec_.erase(old);
        }
        if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_)) != 0) {
            err = "dflash2: begin batched draft capture";
            return false;
        }
        bool recorded = true;
        for (size_t i = 0; i < slots.size() && recorded; ++i)
            recorded = slots[i]->record_context(slots[i]->slot_taps_, inputs[i].rows, err, cs_);
        if (recorded) recorded = record_blocks(slots, drafts, false, err);
        dpct::experimental::command_graph_exec_ptr exec = nullptr;
        if (!finish_capture(cs_, recorded, exec, err)) return false;
        cached = batch_exec_.emplace(key, BatchGraph{exec, 0}).first;
        for (auto* slot : slots) slot->batch_owner_ = this;
        const char* profile = std::getenv("STRATA_SYCL_BATCH_PROFILE");
        if (profile && profile[0] == '1')
            std::fprintf(stderr, "strata batch draft graph profile: slots=%zu capture_ms=%.3f cached=%zu\n",
                         slots.size(), ms_since(capture_started), batch_exec_.size());
    }
    cached->second.used = ++batch_tick_;
    const auto started = Clock::now();
    for (size_t i = 0; i < slots.size(); ++i) {
        auto& slot = *slots[i];
        const auto& input = inputs[i];
        slot.draft_started_ = started;
        slot.pending_drafts_ = input.drafts;
        slot.update_end_ = input.pos + input.rows;
        cs_->memcpy(slot.slot_taps_, input.taps, (size_t) input.rows * slot.taps_.size() * slot.N_ * sizeof(float));
        slot.stage(input.rows, input.pos, kRows, slot.update_end_, input.anchor, cs_);
        slot.log_stage(input.pos, input.rows);
    }
    cs_->ext_oneapi_graph(*cached->second.exec);
    for (size_t i = 0; i < slots.size(); ++i)
        slots[i]->log_fetch(inputs[i].rows, cs_);
    finish_batch_on_queue(slots);
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2 batched draft: ") + e.what();
    return false;
}

bool Dflash2Drafter::finish_draft(int32_t* drafts, float* probs, std::string& err) try {
    if (!finish_context(err)) return false;
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < pending_drafts_;
        drafts[i] = made ? h_out_[i] : 0;
        if (probs) probs[i] = made ? reinterpret_cast<const float*>(h_out_)[16 + i] : 0.0f;
    }
    ms_draft += ms_since(draft_started_);
    ++rounds;
    return true;
} catch (const std::exception& e) {
    err = std::string("dflash2 draft: ") + e.what();
    return false;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    return enqueue_draft(taps, n_new, pos0, anchor, err) && finish_draft(drafts, probs, err);
}

}  // namespace strata::core
