// gpu: batch cap, prefix snapshot/resume, vram report

#include "internal.hpp"

namespace strata::nemotron {

void GpuForward::set_batch_cap(int n) {
    batch_cap_ = n;
    if (impl_) impl_->batch_cap = n;
}

void GpuForward::save_prefix_snapshot(const int32_t* tokens, int64_t n) {
    if (!impl_ || n <= 0) return;
    Impl& I = *impl_;
    I.sync();
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    I.snap_conv.resize(nc);
    I.snap_ssm.resize(ns);
    if (nc) cu(cudaMemcpy(I.snap_conv.data(), I.d_conv_st, nc * sizeof(float), cudaMemcpyDeviceToHost), "snap conv");
    if (ns) cu(cudaMemcpy(I.snap_ssm.data(), I.d_ssm_st, ns * sizeof(float), cudaMemcpyDeviceToHost), "snap ssm");
    I.snap_tokens.assign(tokens, tokens + n);
    I.snap_pos = n;
}

int64_t GpuForward::try_resume_prefix(const int32_t* tokens, int64_t n) {
    if (!impl_ || n <= 0) return 0;
    Impl& I = *impl_;
    const int64_t m = I.snap_pos;
    if (m <= 0 || n < m || (int64_t)I.snap_tokens.size() != m) return 0;
    if (std::memcmp(I.snap_tokens.data(), tokens, (size_t)m * sizeof(int32_t)) != 0) return 0;
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    if (nc) cu(cudaMemcpyAsync(I.d_conv_st, I.snap_conv.data(), nc * sizeof(float), cudaMemcpyHostToDevice, I.st), "restore conv");
    if (ns) cu(cudaMemcpyAsync(I.d_ssm_st, I.snap_ssm.data(), ns * sizeof(float), cudaMemcpyHostToDevice, I.st), "restore ssm");
    pos_ = m;
    I.pos = m;
    return m;
}

namespace {

// the longest common prefix of two id rows
int64_t row_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t m = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < m && a[i] == b[i]) ++i;
    return (int64_t)i;
}

}  // namespace

int64_t GpuForward::try_resume_chat(const std::vector<int32_t>& prompt) {
    if (!impl_ || prompt.empty() || impl_->reuse_slots.empty()) return -1;
    Impl& I = *impl_;
    // the slot row is the previous request rendered up to its last user turn: it is resumable when it is exactly
    // a prefix of the new prompt, the longest such row wins
    int best = -1;
    int64_t best_pos = 0;
    for (size_t k = 0; k < I.reuse_slots.size(); ++k) {
        const Impl::ReuseSlot& S = I.reuse_slots[k];
        if (!S.valid || S.pos <= 0) continue;
        if (row_lcp(prompt, S.row) == S.pos && S.pos > best_pos) {
            best = (int)k;
            best_pos = S.pos;
        }
    }
    if (best < 0) return -1;
    Impl::ReuseSlot& S = I.reuse_slots[(size_t)best];
    if (S.seq != I.seq) {
        // the live state moved since this slot was saved: put it back device-to-device, no host round trip
        const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
        const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
        if (nc) cu(cudaMemcpyAsync(I.d_conv_st, S.d_conv, nc * sizeof(float), cudaMemcpyDeviceToDevice, I.st), "reuse conv d2d");
        if (ns) cu(cudaMemcpyAsync(I.d_ssm_st, S.d_ssm, ns * sizeof(float), cudaMemcpyDeviceToDevice, I.st), "reuse ssm d2d");
        S.seq = I.seq;   // the slot's state is live again
    }
    pos_ = S.pos;
    I.pos = S.pos;
    return S.pos;
}

void GpuForward::save_chat_slot(const int32_t* ids, int64_t n) {
    if (!impl_ || n <= 0 || impl_->reuse_slots.empty()) return;
    Impl& I = *impl_;
    I.sync();
    const int64_t nk = (int64_t)I.reuse_slots.size();
    Impl::ReuseSlot& S = I.reuse_slots[(size_t)(I.reuse_next % nk)];
    I.reuse_next = (I.reuse_next + 1) % nk;
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    if (nc) cu(cudaMemcpyAsync(S.d_conv, I.d_conv_st, nc * sizeof(float), cudaMemcpyDeviceToDevice, I.st), "reuse save conv");
    if (ns) cu(cudaMemcpyAsync(S.d_ssm, I.d_ssm_st, ns * sizeof(float), cudaMemcpyDeviceToDevice, I.st), "reuse save ssm");
    S.row.assign(ids, ids + n);
    S.pos = n;
    S.seq = I.seq;
    S.valid = true;
}

void GpuForward::invalidate_reuse(const std::vector<int32_t>& prompt, int64_t start) {
    if (!impl_ || prompt.empty()) return;
    Impl& I = *impl_;
    // the request wrote KV rows [start, fw.pos()): a slot dies when its boundary row reaches past start and the
    // overwritten rows no longer carry its tokens (LCP < pos) - reset() never touches KV, so this is the only
    // thing guarding the cross-slot KV cache; the resumed slot has pos == start and keeps its rows below it.
    for (size_t k = 0; k < I.reuse_slots.size(); ++k) {
        Impl::ReuseSlot& S = I.reuse_slots[k];
        if (!S.valid) continue;
        if (S.pos > start && row_lcp(prompt, S.row) < S.pos) S.valid = false;
    }
}

std::string GpuForward::vram_report() const {    if (!impl_) return "";
    const Impl& I = *impl_;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "gpu: dense %.1f MiB, kv %.1f MiB (max_ctx %lld), slots %lld x %.2f MiB = %.1f MiB; free at init %.0f MiB of %.0f MiB; hits %llu misses %llu; pinned moe layers %d",
                  I.dense_bytes / 1048576.0, I.kv_bytes / 1048576.0, (long long)I.max_ctx, (long long)I.n_slots,
                  I.slot_bytes / 1048576.0, I.slots_bytes / 1048576.0, I.slices_free_b / 1048576.0,
                  I.slices_total_b / 1048576.0, (unsigned long long)I.hits, (unsigned long long)I.misses,
                  I.pinned_moe_layers);
    return buf;
}
}  // namespace strata::nemotron
