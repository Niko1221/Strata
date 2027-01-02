// engine/src/inkling2/sycl/ink_sycl_backend.cpp - InkBackend plugin for Intel Arc SYCL (dg2 + bmg_g31 B70)
// CRITICAL BATTLEMAGE B70 RULE: Zero reqd_sub_group_size(8); strictly SG16!
// MIT License - Copyright (c) 2026 Strata contributors
#include "../ink_backend.h"
#include "../ink_vision.h"
#include "strata/core/ink_kv_rule.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#define INK_SYCL_WITH_MODEL_FILE 1
#include "ink_sy_fit.h"
#include "ink_sy_runner.h"

namespace {
#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor(101)))
#endif
void ink_sycl_early_l0_v1_init() {
    ink_sycl::ensure_l0_v1_default();
}
struct InkSyclEarlyInitGuard {
    InkSyclEarlyInitGuard() { ink_sycl::ensure_l0_v1_default(); }
};
static InkSyclEarlyInitGuard g_ink_sycl_early_init_guard;
}  // namespace

namespace ink2 {

class SyclInkBackend final : public InkBackend {
public:
    const char* backend_name() const noexcept override { return mod_.ep2_active ? "sycl-ep2" : "sycl"; }

    bool dspark_ready() const override { return runner_.use_dflash2 || runner_.use_dspark; }

    // The one drafter rule, principle 2 (strata/core/ink_draft_rule.hpp): on a hybrid load (experts not all in VRAM) a draft step costs extra expert reads, so from 2048 tokens on the step is plain.
    bool draft_plain_now(int ctx_pos) const override {
        if (!runner_.use_dflash2) return false;
        return strata::core::ink_draft_plain_step(mod_.n_host_experts > 0, ctx_pos, draft_user_on_);
    }

    int effective_chunk() const override { return effective_chunk_; }

    bool supports_candidates() const noexcept override {
        return ink_sycl::arc_cfg().active || ink_sycl::is_bmg_gpu();
    }

    bool prefers_candidate_rows() const noexcept override {
        return ink_sycl::arc_cfg().active || ink_sycl::is_bmg_gpu();
    }

    bool supports_sampled_spec() const noexcept override {
        return runner_.use_dflash2 && (ink_sycl::arc_cfg().active || ink_sycl::is_bmg_gpu());
    }

    std::string device_info() const override {
        const auto& d = ink_sycl::dev_caps();
        std::string info = d.name + " (" + d.platform + ", " +
               std::to_string((int)(d.global_mem / (1024ull * 1024ull * 1024ull))) + " GiB, SG16)";
        if (mod_.ep2_active) {
            info += " + " + mod_.ep2_dev1_name + " (" +
                    std::to_string((int)(mod_.ep2_dev1_mem / (1024ull * 1024ull * 1024ull))) +
                    " GiB) [EP-2GPU split=" + std::to_string(mod_.ep2_split) + ", " +
                    (mod_.ep2_p2p ? "p2p" : "pinned") + "]";
        }
        return info;
    }

    // The main card's memory alone (the picture-reader rule, ink_vision_policy.h; stats() adds the second card's in ep2).
    size_t primary_device_bytes() const override { return (size_t)ink_sycl::dev_caps().global_mem; }

    BackendStats stats() const override {
        BackendStats s;
        s.total_experts = (size_t)mod_.man.c.n_phys * (size_t)mod_.man.c.n_experts;
        s.vram_experts_loaded = (size_t)mod_.n_vram_experts;
        s.ram_experts_loaded = (size_t)mod_.n_host_experts;
        s.vram_used_bytes = ink_sycl::dev_bytes_allocated() + mod_.vram_expert_bytes_g1;
        s.vram_total_bytes = ink_sycl::dev_caps().global_mem + (mod_.ep2_active ? mod_.ep2_dev1_mem : 0);
        s.active_slots = active_slots_;
        s.max_slots = runner_.max_slots;
        s.kv_dtype = kv_dtype_;
        return s;
    }

    bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) override {
        if (kv_dtype_is_int_quant(opts.kv_dtype)) {
            err = "sycl: --kv k8v4/k8v8 is not supported on the SYCL backend (allocates fp16-sized pages); use --kv fp8 or fp16";
            return false;
        }
        ink_sycl::apply_gpu_index(opts.gpu_index, opts.gpus);
        if (const char* v2 = std::getenv("UR_LOADER_USE_LEVEL_ZERO_V2")) {
            std::fprintf(stderr, "[ink_sycl] Level Zero adapter: %s%s\n", (v2[0] == '1') ? "V2" : "V1", ink_sycl::intel_battlemage_pci_present() ? " (Battlemage GPU present)" : "");
        }
        const auto& acfg = ink_sycl::arc_cfg();
        const int par = std::max(1, std::min(64, opts.parallel));
        const int ctx = std::max(256, opts.max_ctx);
        const size_t gpu_mem_pre = ink_sycl::dev_caps().global_mem;
        kv_dtype_ = opts.kv_dtype;

        effective_chunk_ = (acfg.active && opts.chunk_auto) ? acfg.effective_chunk : 0;
        if (effective_chunk_ == 0 && opts.chunk_auto && ink_sycl::is_bmg_gpu() && par == 1) {
            effective_chunk_ = (ctx <= 131072 && gpu_mem_pre >= (28ull << 30)) ? 4096 : 2048;
        }
        if (effective_chunk_ > 2048 && ctx > 131072) effective_chunk_ = 2048;

        if (opts.draft_forced && !std::getenv("STRATA_INK_DRAFTER")) ink_sycl::sy_setenv("STRATA_INK_DRAFTER", "dflash2", 0);   // --draft on
        std::string df2_path = opts.enable_dspark ? ink_sycl::df2_resolve_path(model.path, opts.dspark_path) : "";
        {   // asked for by name: --draft on, or STRATA_INK_DRAFTER=dflash2 (never vetoed, never cut to plain steps)
            const char* de = std::getenv("STRATA_INK_DRAFTER");
            const std::string dl = de ? ink_sycl::to_lower_ascii(de) : "";
            draft_user_on_ = opts.draft_forced || dl == "dflash2" || dl == "df2";
        }

        // Build geometry BEFORE final KV & chunk decision so INK-16 VRAM planning can automatically pick
        // Hybrid FP8 Global KV (lossless FP16 SWA!) and compact chunk on 8-16 GB Intel Arc cards when FP16
        // KV would push experts to Host RAM or fail fit!
        const auto& mc = model.m.c;
        ink_sycl::InkSyFitGeom fit;
        const int core_len = mc.core_end - mc.core_start;
        for (int v = 0; v < mc.n_visits; ++v) {
            const int ip = (v < mc.core_start) ? v
                         : (v < mc.core_start + core_len * mc.num_passes)
                             ? (mc.core_start + (v - mc.core_start) % core_len)
                             : (mc.core_end + (v - mc.core_start - core_len * mc.num_passes));
            fit.visit_is_swa.push_back(mc.is_swa[ip] ? 1 : 0);
        }
        fit.swa_win = mc.swa_win;
        fit.wide_swa_ring = ink_sycl::is_bmg_gpu();
        fit.n_kv = mc.n_kv;
        fit.head_dim = mc.head_dim;
        fit.hidden = mc.hidden;
        fit.dflash2 = !df2_path.empty();
        fit.dspark = !fit.dflash2 && opts.enable_dspark && ink2::dormant_dspark_allowed() && model.m.dspark.present;
        fit.vision = false;
        vision_path_ = opts.vision_path;
        fit.sc_elem_bytes = (acfg.fast && acfg.use_bf16_sconv) ? 2 : 4;
        fit.intelarc_active = acfg.active;

        size_t est_exp_bytes = 0;
        for (const auto& e : model.expert_directory()) est_exp_bytes += ((size_t)e.body_bytes + 4095ull) & ~4095ull;
        constexpr size_t kEstTrunkBytes = 1600ull << 20;
        const size_t pad_b = (acfg.active ? (size_t)acfg.headroom_reserve_mib : (gpu_mem_pre >= (24ull << 30) ? 512ull : 384ull)) << 20;

        // On <= 17 GiB Intel Arc cards with --chunk auto, keep chunk at 512 if a larger chunk would push experts off VRAM (INK-16)
        if (opts.chunk_auto && gpu_mem_pre <= (17ull << 30) && effective_chunk_ > 512) {
            ink_sycl::InkSyFitGeom gf = fit;
            gf.kv_elem_bytes = (kv_dtype_ == KvDtype::FP8_E4M3) ? 1 : 2;
            const size_t res_big = ink_sycl::ink_sy_runner_reserve(gf, par, ctx, effective_chunk_) + pad_b;
            if (kEstTrunkBytes + est_exp_bytes + res_big > gpu_mem_pre) {
                effective_chunk_ = 512;
            }
        }
        const int run_chunk = (effective_chunk_ > 0) ? effective_chunk_ : opts.chunk;
        const int batch_cap = std::max(256, std::max(run_chunk, par));

        {
            std::string kv_why = "--kv given";
            if (opts.kv_dtype_auto) {
                strata::core::InkKvAutoIn ai;
                ai.parallel = opts.parallel;
                ai.fp8_by_default = acfg.fast && acfg.use_fp8_kv_auto &&
                                     (!acfg.is_bmg || ctx >= 16384 || ink_sycl::env_truthy_arc("STRATA_INK_INTELARC_FP8_KV"));
                ai.fp8_from_slots = strata::core::kKvManySlots;
                ai.fp16_why = "Intel default: FP16 (FP8 from 16 slots or when FP16 KV would spill experts/fail fit)";
                const strata::core::InkKvAutoOut ao = strata::core::ink_kv_auto_rule(ai);
                kv_dtype_ = ao.kind == strata::core::InkKvKind::FP8 ? KvDtype::FP8_E4M3 : KvDtype::FP16;
                kv_why = ai.fp8_by_default ? std::string("the Intel Arc fast set stores FP8 K/V") : ao.why;

                // INK-16: When --kv auto picked FP16, check if FP16 KV would spill experts off VRAM or fail fit
                // while Hybrid FP8 Global KV (lossless FP16 SWA!) saves >= 256 MiB for experts/KV!
                if (kv_dtype_ == KvDtype::FP16) {
                    ink_sycl::InkSyFitGeom g16 = fit; g16.kv_elem_bytes = 2;
                    ink_sycl::InkSyFitGeom g8  = fit; g8.kv_elem_bytes = 1;
                    const size_t r16 = ink_sycl::ink_sy_runner_reserve(g16, par, ctx, run_chunk);
                    const size_t r8  = ink_sycl::ink_sy_runner_reserve(g8,  par, ctx, run_chunk);
                    const size_t saved = (r16 > r8) ? (r16 - r8) : 0;
                    const bool spills_experts = (kEstTrunkBytes + est_exp_bytes + r16 + pad_b > gpu_mem_pre);
                    if (spills_experts && saved >= (256ull << 20)) {
                        kv_dtype_ = KvDtype::FP8_E4M3;
                        char msg[160];
                        std::snprintf(msg, sizeof msg, "VRAM planning: Hybrid FP8 global K/V frees %.2f GiB VRAM for experts (SWA stays FP16)",
                                      (double)saved / 1073741824.0);
                        kv_why = msg;
                    }
                }
            }
            std::fprintf(stderr, "%s\n", strata::core::ink_kv_choice_line("sycl", kv_dtype_ == KvDtype::FP8_E4M3 ? strata::core::InkKvKind::FP8 : strata::core::InkKvKind::FP16,
                                                                          !opts.kv_dtype_auto, kv_why).c_str());
        }
        const bool want_fp8_kv = (kv_dtype_ == KvDtype::FP8_E4M3);
        fit.kv_elem_bytes = want_fp8_kv ? 1 : 2;
        const size_t extra_reserve = ink_sycl::ink_sy_runner_reserve(fit, par, ctx, run_chunk);
        ink_sycl::ensure_l0_v1_default();
        mod_.draft_probe = {};
        mod_.draft_probe.bytes = fit.dflash2 ? ink_sycl::ink_sy_df2_bytes(par) : 0;
        mod_.draft_probe.user_on = draft_user_on_;
        if (model.kind == ModelSourceKind::Strata) {
            if (!mod_.load(model.path, opts.vram_experts_gb, err, extra_reserve, opts.gpus, opts.gpu_ids, opts.ep_split)) return false;
        } else {
            if (!mod_.load_from_model_file(model, opts.vram_experts_gb, err, extra_reserve)) return false;
        }
        if (mod_.draft_probe.vetoed) {   // the one drafter rule: it would move the model off full residency or cut the expert tier
            fprintf(stderr, "%s\n", mod_.draft_probe.line.c_str());
            df2_path.clear();
            fit.dflash2 = false;
        }
        {
            const size_t gpu_mem = ink_sycl::dev_caps().global_mem;
            const size_t used = ink_sycl::dev_bytes_allocated();
            const size_t avail = gpu_mem > used ? gpu_mem - used : 0;
            const std::string why = ink_sycl::ink_sy_fit_message(fit, par, ctx, run_chunk, avail);
            if (!why.empty()) {
                err = why;
                return false;
            }
        }
        if (!runner_.init(mod_, par, ctx, batch_cap, !fit.dflash2 && opts.enable_dspark && ink2::dormant_dspark_allowed(),
                          err, want_fp8_kv, df2_path)) {
            return false;
        }
        slot_used_.assign((size_t)par, 0);
        const size_t ckpt_cap = (size_t)std::min(par, kMaxCkptSlots);
        prompt_ckpts_.assign(ckpt_cap, PromptCkpt{});
        shared_ckpts_.assign(ckpt_cap, PromptCkpt{});
        return true;
    }

    bool alloc_slot(int slot, int /*max_ctx*/, KvDtype /*kv_dtype*/, std::string& err) override {
        if (slot < 0 || slot >= runner_.max_slots) { err = "sycl slot out of range"; return false; }
        if (!slot_used_[slot]) { slot_used_[slot] = 1; ++active_slots_; }
        clear_slot_ckpts(slot);
        runner_.reset_slot(slot);
        return true;
    }

    void free_slot(int slot) override {
        if (slot >= 0 && slot < runner_.max_slots && slot_used_[slot]) {
            slot_used_[slot] = 0;
            --active_slots_;
            clear_slot_ckpts(slot);
            runner_.reset_slot(slot);
        }
    }

    void reset_slot(int slot) override {
        clear_slot_ckpts(slot);
        runner_.reset_slot(slot);
    }

    // Prompt-end & shared-prefix conversation checkpoints (#6627 parity with CUDA/HIP/Metal/CPU):
    // Global KV at [0..seq_len-1] is append-only and never overwritten by generation; save/restore
    // only the ShortConv histories (~3.7 MiB), 40 SWA KV rings (<=164 MiB host RAM), and DSpark f_rnn.
    // Bounded to at most kMaxCkptSlots slots and kMaxHostCkptBytes per slot; reset/free releases host RAM.
    bool save_prompt_checkpoint(int slot, int seq_len) override {
        return save_checkpoint(slot, seq_len, false);
    }
    bool restore_prompt_checkpoint(int slot, int seq_len) override {
        return restore_checkpoint(slot, seq_len, false);
    }
    bool supports_shared_checkpoint() const override {
        const bool has_sc = runner_.use_bf16_sc ? !runner_.sc_hist_k16.empty() : !runner_.sc_hist_k.empty();
        return runner_.mod != nullptr && has_sc && runner_.max_slots <= kMaxCkptSlots;
    }
    bool save_shared_checkpoint(int slot, int seq_len) override {
        return save_checkpoint(slot, seq_len, true);
    }
    bool restore_shared_checkpoint(int slot, int seq_len) override {
        return restore_checkpoint(slot, seq_len, true);
    }

    void clear_slot_ckpts(int slot) {
        if (slot >= 0 && slot < (int)prompt_ckpts_.size()) prompt_ckpts_[slot].clear();
        if (slot >= 0 && slot < (int)shared_ckpts_.size()) shared_ckpts_[slot].clear();
    }

    bool save_checkpoint(int slot, int seq_len, bool shared) {
        auto& ckpts = shared ? shared_ckpts_ : prompt_ckpts_;
        const bool has_sc = runner_.use_bf16_sc ? !runner_.sc_hist_k16.empty() : !runner_.sc_hist_k.empty();
        if (slot < 0 || slot >= (int)ckpts.size() || seq_len <= 0 || seq_len > runner_.max_ctx ||
            runner_.mod == nullptr || !has_sc) {
            std::fprintf(stderr, "[ink_sycl] checkpoint save skipped (slot=%d/%zu seq_len=%d max_ctx=%d has_sc=%d)\n",
                         slot, ckpts.size(), seq_len, runner_.max_ctx, (int)has_sc);
            return false;
        }
        const auto& c = mod_.man.c;
        const size_t row = (size_t)c.n_kv * (size_t)c.head_dim;
        const size_t sc_kv_elems = 3ul * 1024;
        const size_t sc_d_elems = 3ul * (size_t)c.hidden;
        const size_t sc_eb = runner_.use_bf16_sc ? sizeof(uint16_t) : sizeof(float);

        // INK-08 (#7772): Battlemage uses a 2048-entry SWA ring (320 MiB > 256 MiB ceiling), but only the
        // most recent keep = min(seq_len, c.swa_win) <= 1024 positions are live (<= 160 MiB for ANY prompt length!).
        size_t need_bytes = (size_t)c.n_visits * (2 * sc_kv_elems + 2 * sc_d_elems) * sc_eb;
        for (int v = 0; v < c.n_visits; ++v) {
            if (!c.is_swa[c.phys_for_visit(v)]) continue;
            const size_t keep = std::min<size_t>((size_t)seq_len, (size_t)c.swa_win);
            need_bytes += 2 * keep * row * sizeof(uint16_t);
        }
        if (runner_.use_dspark && runner_.dsp_frnn_slot != nullptr) {
            need_bytes += (size_t)c.hidden * sizeof(float);
        }
        const bool save_df2 = runner_.use_dflash2 && runner_.df2.loaded &&
                              (need_bytes + (size_t)ink_sycl::df2_cfg::kL * 2 * ink_sycl::df2_cfg::kRingCap * ink_sycl::df2_cfg::kKV * 2 <= kMaxHostCkptBytes);
        if (need_bytes > kMaxHostCkptBytes) {
            std::fprintf(stderr, "[ink_sycl] checkpoint save refused (seq_len=%d need=%.1f MiB > cap=%.1f MiB)\n",
                         seq_len, need_bytes / 1048576.0, kMaxHostCkptBytes / 1048576.0);
            return false;
        }

        PromptCkpt& ck = ckpts[slot];
        ck.valid = false;
        ck.bf16_sc = runner_.use_bf16_sc;
        ck.sc_k.resize((size_t)c.n_visits);
        ck.sc_v.resize((size_t)c.n_visits);
        ck.sc_attn.resize((size_t)c.n_visits);
        ck.sc_mlp.resize((size_t)c.n_visits);
        ck.swa_k.resize((size_t)c.n_visits);
        ck.swa_v.resize((size_t)c.n_visits);
        ck.swa_start_idx.assign((size_t)c.n_visits, 0);
        ck.swa_keep.assign((size_t)c.n_visits, 0);
        for (int v = 0; v < c.n_visits; ++v) {
            const size_t kv_b = sc_kv_elems * sc_eb;
            const size_t d_b  = sc_d_elems * sc_eb;
            ck.sc_k[v].resize(kv_b);
            ck.sc_v[v].resize(kv_b);
            ck.sc_attn[v].resize(d_b);
            ck.sc_mlp[v].resize(d_b);
            if (!runner_.use_bf16_sc) {
                ink_sycl::d2h(ck.sc_k[v].data(), runner_.sc_hist_k[v] + (size_t)slot * sc_kv_elems, kv_b);
                ink_sycl::d2h(ck.sc_v[v].data(), runner_.sc_hist_v[v] + (size_t)slot * sc_kv_elems, kv_b);
                ink_sycl::d2h(ck.sc_attn[v].data(), runner_.sc_hist_attn[v] + (size_t)slot * sc_d_elems, d_b);
                ink_sycl::d2h(ck.sc_mlp[v].data(), runner_.sc_hist_mlp[v] + (size_t)slot * sc_d_elems, d_b);
            } else {
                ink_sycl::d2h(ck.sc_k[v].data(), runner_.sc_hist_k16[v] + (size_t)slot * sc_kv_elems, kv_b);
                ink_sycl::d2h(ck.sc_v[v].data(), runner_.sc_hist_v16[v] + (size_t)slot * sc_kv_elems, kv_b);
                ink_sycl::d2h(ck.sc_attn[v].data(), runner_.sc_hist_attn16[v] + (size_t)slot * sc_d_elems, d_b);
                ink_sycl::d2h(ck.sc_mlp[v].data(), runner_.sc_hist_mlp16[v] + (size_t)slot * sc_d_elems, d_b);
            }
            if (!c.is_swa[c.phys_for_visit(v)]) {
                ck.swa_k[v].clear();
                ck.swa_v[v].clear();
                continue;
            }
            const size_t stride = (size_t)runner_.visit_kv_stride[v];
            const size_t keep = std::min<size_t>((size_t)seq_len, std::min<size_t>((size_t)c.swa_win, stride));
            const size_t start_pos = (size_t)seq_len - keep;
            const size_t start_idx = start_pos % stride;
            const size_t n1 = std::min(keep, stride - start_idx);
            const size_t n2 = keep - n1;
            ck.swa_start_idx[v] = start_idx;
            ck.swa_keep[v] = keep;
            ck.swa_k[v].resize(keep * row);
            ck.swa_v[v].resize(keep * row);
            const size_t slot_off = (size_t)slot * stride * row;
            ink_sycl::d2h(ck.swa_k[v].data(), runner_.kv_k[v] + slot_off + start_idx * row, n1 * row * sizeof(uint16_t));
            ink_sycl::d2h(ck.swa_v[v].data(), runner_.kv_v[v] + slot_off + start_idx * row, n1 * row * sizeof(uint16_t));
            if (n2 > 0) {
                ink_sycl::d2h(ck.swa_k[v].data() + n1 * row, runner_.kv_k[v] + slot_off, n2 * row * sizeof(uint16_t));
                ink_sycl::d2h(ck.swa_v[v].data() + n1 * row, runner_.kv_v[v] + slot_off, n2 * row * sizeof(uint16_t));
            }
        }
        if (runner_.use_dspark && runner_.dsp_frnn_slot != nullptr) {
            ck.frnn.resize((size_t)c.hidden);
            ink_sycl::d2h(ck.frnn.data(), runner_.dsp_frnn_slot + (size_t)slot * (size_t)c.hidden, (size_t)c.hidden * sizeof(float));
        } else {
            ck.frnn.clear();
        }
        if (save_df2) {
            runner_.df2.save_slot_ring(slot, ck.df2_ring);
        } else {
            ck.df2_ring.clear();
        }
        ink_sycl::wait();
        ck.seq_len = seq_len;
        ck.valid = true;
        return true;
    }

    bool restore_checkpoint(int slot, int seq_len, bool shared) {
        auto& ckpts = shared ? shared_ckpts_ : prompt_ckpts_;
        const bool has_sc = runner_.use_bf16_sc ? !runner_.sc_hist_k16.empty() : !runner_.sc_hist_k.empty();
        if (slot < 0 || slot >= (int)ckpts.size() || runner_.mod == nullptr || !has_sc) return false;
        const PromptCkpt& ck = ckpts[slot];
        if (!ck.valid || ck.seq_len != seq_len || ck.bf16_sc != runner_.use_bf16_sc) return false;
        const auto& c = mod_.man.c;
        const size_t row = (size_t)c.n_kv * (size_t)c.head_dim;
        const size_t sc_kv_elems = 3ul * 1024;
        const size_t sc_d_elems = 3ul * (size_t)c.hidden;
        for (int v = 0; v < c.n_visits; ++v) {
            if (!runner_.use_bf16_sc) {
                ink_sycl::h2d(runner_.sc_hist_k[v] + (size_t)slot * sc_kv_elems, ck.sc_k[v].data(), ck.sc_k[v].size());
                ink_sycl::h2d(runner_.sc_hist_v[v] + (size_t)slot * sc_kv_elems, ck.sc_v[v].data(), ck.sc_v[v].size());
                ink_sycl::h2d(runner_.sc_hist_attn[v] + (size_t)slot * sc_d_elems, ck.sc_attn[v].data(), ck.sc_attn[v].size());
                ink_sycl::h2d(runner_.sc_hist_mlp[v] + (size_t)slot * sc_d_elems, ck.sc_mlp[v].data(), ck.sc_mlp[v].size());
            } else {
                ink_sycl::h2d(runner_.sc_hist_k16[v] + (size_t)slot * sc_kv_elems, ck.sc_k[v].data(), ck.sc_k[v].size());
                ink_sycl::h2d(runner_.sc_hist_v16[v] + (size_t)slot * sc_kv_elems, ck.sc_v[v].data(), ck.sc_v[v].size());
                ink_sycl::h2d(runner_.sc_hist_attn16[v] + (size_t)slot * sc_d_elems, ck.sc_attn[v].data(), ck.sc_attn[v].size());
                ink_sycl::h2d(runner_.sc_hist_mlp16[v] + (size_t)slot * sc_d_elems, ck.sc_mlp[v].data(), ck.sc_mlp[v].size());
            }
            if (ck.swa_k[v].empty()) continue;
            const size_t stride = (size_t)runner_.visit_kv_stride[v];
            const size_t start_idx = ck.swa_start_idx[v];
            const size_t keep = ck.swa_keep[v];
            const size_t n1 = std::min(keep, stride - start_idx);
            const size_t n2 = keep - n1;
            const size_t slot_off = (size_t)slot * stride * row;
            ink_sycl::h2d(runner_.kv_k[v] + slot_off + start_idx * row, ck.swa_k[v].data(), n1 * row * sizeof(uint16_t));
            ink_sycl::h2d(runner_.kv_v[v] + slot_off + start_idx * row, ck.swa_v[v].data(), n1 * row * sizeof(uint16_t));
            if (n2 > 0) {
                ink_sycl::h2d(runner_.kv_k[v] + slot_off, ck.swa_k[v].data() + n1 * row, n2 * row * sizeof(uint16_t));
                ink_sycl::h2d(runner_.kv_v[v] + slot_off, ck.swa_v[v].data() + n1 * row, n2 * row * sizeof(uint16_t));
            }
        }
        if (runner_.use_dspark && runner_.dsp_frnn_slot != nullptr && !ck.frnn.empty()) {
            ink_sycl::h2d(runner_.dsp_frnn_slot + (size_t)slot * (size_t)c.hidden, ck.frnn.data(), ck.frnn.size() * sizeof(float));
        }
        if (runner_.use_dflash2 && runner_.df2.loaded) {
            if (!ck.df2_ring.empty()) runner_.df2.restore_slot_ring(slot, ck.df2_ring);
            else runner_.df2.reset_slot(slot, seq_len);
        }
        runner_.snapshot_slot(slot);
        if (runner_.last_ver_slot == slot) runner_.last_ver_slot = -1;
        ink_sycl::wait();
        return true;
    }

    void hint_prompt_len(int slot, int prompt_len) override {
        if (runner_.use_dflash2) {
            runner_.df2.hint_prompt_len(slot, prompt_len);
            runner_.warmup_decode_graphs(slot, prompt_len);
        }
    }
    void snapshot_slot(int slot) override { runner_.snapshot_slot(slot); }
    void rollback_slot(int slot, int keep_len) override { runner_.rollback_slot(slot, keep_len); }

    bool set_tail_skip(const std::string& spec, std::string& err) override {
        if (!ink_sycl::is_bmg_gpu()) {   // the tail skip kernels are the Battlemage ones; other Arc cards keep the exact answers
            err = "tail skip is available on Intel Arc Battlemage only";
            return false;
        }
        strata::ink::InkTailCfg cfg;
        if (!strata::ink::ink_tail_parse(spec, cfg, err)) return false;
        strata::ink::ink_tail_cfg() = cfg;
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        if (!runner_.graphs.empty() || runner_.tree_commit_graph_exec) {
            try { ink_sycl::wait(); } catch (...) {}
            runner_.graphs.clear();
            runner_.tree_commit_graph_exec.reset();
        }
#endif
        if (cfg.stats && runner_.b_tail_stats) {
            ink_sycl::dzero(runner_.b_tail_stats,
                            (size_t)strata::ink::kInkTailVisits * strata::ink::kInkTailStatW * sizeof(uint64_t));
            ink_sycl::wait();
        }
        return true;
    }

    bool tail_stats(std::vector<uint64_t>& out, bool reset) override {
        if (!runner_.b_tail_stats) return false;
        const size_t n = (size_t)strata::ink::kInkTailVisits * strata::ink::kInkTailStatW;
        out.resize(n, 0);
        ink_sycl::d2h(out.data(), runner_.b_tail_stats, n * sizeof(uint64_t));
        ink_sycl::wait();
        if (reset) {
            ink_sycl::dzero(runner_.b_tail_stats, n * sizeof(uint64_t));
            ink_sycl::wait();
        }
        return true;
    }

    bool forward_batch(const StepBatch& batch, float* logits_out, TapCapture* taps_out, std::string& err) override {
        if (batch.n_tokens <= 0) return true;
        const int M_tot = batch.n_tokens;
        const int D = mod_.man.c.hidden;
        const int V = mod_.man.c.vocab_unpadded;
        const int cap = runner_.max_batch;

        if (taps_out != nullptr) {
            for (int t = 0; t < 4; ++t) taps_out->taps[t].assign((size_t)M_tot * D, 0.0f);
        }
        std::vector<float> chunk_taps;
        int dst_logit_row = 0;
        for (int off = 0; off < M_tot; off += cap) {
            const int M = std::min(cap, M_tot - off);
            if (taps_out != nullptr) chunk_taps.resize((size_t)4 * M * D);
            std::vector<uint8_t> is_img;
            std::vector<float> img_emb;
            bool any_img = false;
            for (int m = 0; m < M; ++m) if (batch.img_embed_idx[off + m] >= 0) { any_img = true; break; }
            if (any_img && batch.img_embeds) {
                is_img.assign((size_t)M, 0);
                img_emb.assign((size_t)M * D, 0.0f);
                for (int m = 0; m < M; ++m) {
                    const int idx = batch.img_embed_idx[off + m];
                    if (idx >= 0) {
                        is_img[m] = 1;
                        std::memcpy(img_emb.data() + (size_t)m * D,
                                    batch.img_embeds + (size_t)idx * D,
                                    (size_t)D * sizeof(float));
                    }
                }
            }

            std::vector<int> want_idx;
            if (logits_out != nullptr) {
                for (int m = 0; m < M; ++m) if (batch.want_logits[off + m] != 0) want_idx.push_back(m);
            }
            const int n_want = (int)want_idx.size();
            float* chunk_lg = (n_want > 0 && logits_out != nullptr) ? (logits_out + (size_t)dst_logit_row * V) : nullptr;
            int mode = 0;
            if (n_want == 1 && want_idx[0] == M - 1) mode = 1;
            else if (n_want > 0) mode = 2;

            if (!runner_.forward_batch(batch.token_ids.data() + off, batch.slot_ids.data() + off, batch.pos.data() + off, M,
                                       any_img ? is_img.data() : nullptr, any_img ? img_emb.data() : nullptr,
                                       mode, chunk_lg, nullptr, batch.capture_taps,
                                       (mode == 2) ? want_idx.data() : nullptr, n_want,
                                       nullptr, nullptr, nullptr,
                                       taps_out ? chunk_taps.data() : nullptr)) {
                err = "sycl forward_batch failed"; return false;
            }
            if (taps_out != nullptr) {
                for (int t = 0; t < 4; ++t) {
                    std::memcpy(taps_out->taps[t].data() + (size_t)off * D,
                                chunk_taps.data() + (size_t)t * M * D,
                                (size_t)M * D * sizeof(float));
                }
            }
            dst_logit_row += n_want;
        }
        return true;
    }

    bool forward_batch_cand(const StepBatch& batch, CandRows& out, std::string& err) override {
        if (batch.n_tokens <= 0) { out.rows = 0; out.k = 0; return true; }
        const int M_tot = batch.n_tokens;
        const int D = mod_.man.c.hidden;
        const int V = mod_.man.c.vocab_unpadded;
        const int cap = runner_.max_batch;
        const int n_tot_want = batch.count_logits();
        out.rows = n_tot_want;
        out.k = std::min(kInkCandidates, V);
        out.val.assign((size_t)n_tot_want * kInkCandidates, -1e38f);
        out.idx.assign((size_t)n_tot_want * kInkCandidates, 0);
        out.finite.assign((size_t)n_tot_want, 1);

        int dst_row = 0;
        for (int off = 0; off < M_tot; off += cap) {
            const int M = std::min(cap, M_tot - off);
            std::vector<uint8_t> is_img;
            std::vector<float> img_emb;
            bool any_img = false;
            for (int m = 0; m < M; ++m) if (batch.img_embed_idx[off + m] >= 0) { any_img = true; break; }
            if (any_img && batch.img_embeds) {
                is_img.assign((size_t)M, 0);
                img_emb.assign((size_t)M * D, 0.0f);
                for (int m = 0; m < M; ++m) {
                    const int idx = batch.img_embed_idx[off + m];
                    if (idx >= 0) {
                        is_img[m] = 1;
                        std::memcpy(img_emb.data() + (size_t)m * D,
                                    batch.img_embeds + (size_t)idx * D,
                                    (size_t)D * sizeof(float));
                    }
                }
            }
            std::vector<int> want_idx;
            for (int m = 0; m < M; ++m) if (batch.want_logits[off + m] != 0) want_idx.push_back(m);
            const int n_want = (int)want_idx.size();
            const int mode = (n_want > 0) ? 2 : 0;
            if (!runner_.forward_batch(batch.token_ids.data() + off, batch.slot_ids.data() + off, batch.pos.data() + off, M,
                                       any_img ? is_img.data() : nullptr, any_img ? img_emb.data() : nullptr,
                                       mode, nullptr, nullptr, batch.capture_taps,
                                       (mode == 2) ? want_idx.data() : nullptr, n_want,
                                       (mode == 2) ? (out.val.data() + (size_t)dst_row * kInkCandidates) : nullptr,
                                       (mode == 2) ? (out.idx.data() + (size_t)dst_row * kInkCandidates) : nullptr,
                                       (mode == 2) ? (out.finite.data() + dst_row) : nullptr)) {
                err = "sycl forward_batch_cand failed";
                return false;
            }
            dst_row += n_want;
        }
        return true;
    }

    int dspark_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft,
                     int32_t* out_draft_ids, std::string& /*err*/) override {
        if (runner_.use_dflash2 && max_draft > 0) {
            return runner_.dflash2_draft(slot, anchor_tok, anchor_pos, max_draft, out_draft_ids);
        }
        if (!runner_.use_dspark || max_draft <= 0) return 0;
        int tmp[7]{};
        int n = runner_.dspark_draft_block8(slot, anchor_tok, anchor_pos, tmp);
        int ret = std::min(n, max_draft);
        for (int i = 0; i < ret; ++i) out_draft_ids[i] = tmp[i];
        return ret;
    }

    int dspark_spec_step_greedy(int slot, int32_t anchor_tok, int anchor_pos, int max_emit,
                                int32_t* out_emitted, int* out_drafted, std::string& err) override {
        if (!runner_.use_dflash2) return 0;
        const int r = runner_.dflash2_spec_step_greedy(slot, anchor_tok, anchor_pos, max_emit, out_emitted, out_drafted);
        if (r < 0) err = "sycl dflash2 greedy spec step failed";
        return r;
    }

    int dspark_spec_step_sampled(int slot, int32_t anchor_tok, int anchor_pos, int max_emit,
                                 float temperature, int top_k, float top_p, float min_p,
                                 uint64_t rng_seed, uint64_t rng_offset,
                                 int32_t* out_emitted, int* out_drafted, std::string& err) override {
        if (!runner_.use_dflash2 || !(ink_sycl::arc_cfg().active || ink_sycl::is_bmg_gpu())) return 0;
        // the shared hook passes a (seed, offset) pair; the runner takes one 64-bit step seed
        const uint64_t step_seed = rng_seed ^ (rng_offset * 0x9e3779b97f4a7c15ull);
        const int r = runner_.dflash2_spec_step_sampled(
            slot, anchor_tok, anchor_pos, max_emit,
            temperature, top_k, top_p, min_p, step_seed,
            out_emitted, out_drafted);
        if (r < 0) err = "sycl dflash2 sampled spec step failed";
        return r;
    }

    bool encode_image(const ImageRec& img, std::vector<float>& out_embeds, std::string& err) override {
        if (vision_path_.empty() || img.file.empty()) return false;
        const size_t gpu_mem = ink_sycl::dev_caps().global_mem;
        const size_t vis_need_b = 1100ull << 20;  // ~636 MiB ViT weights + ~464 MiB activations/headroom
        std::vector<ink_sycl::InkSyclModel::ShedExpertSlab> shed;

        auto drop_graphs = [&]() {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
            if (!runner_.graphs.empty() || runner_.tree_commit_graph_exec) {
                try { ink_sycl::wait(); } catch (...) {}
                runner_.graphs.clear();
                runner_.tree_commit_graph_exec.reset();
            }
#endif
        };

        auto ensure_headroom = [&](size_t need_b) {
            const size_t used = ink_sycl::dev_bytes_allocated();
            const size_t free_b = (gpu_mem > used) ? (gpu_mem - used) : 0;
            if (free_b < need_b && !mod_.vram_exp_slabs.empty()) {
                drop_graphs();
                const size_t freed = mod_.shed_vram_experts_for_vision(need_b - free_b, shed);
                if (freed > 0) {
                    std::fprintf(stderr, "[ink_sycl_vis] elastic VRAM shed: freed %.1f MiB (%zu expert slabs -> host RAM) for GPU Vision\n",
                                 freed / 1048576.0, shed.size());
                }
            }
        };

        if (!runner_.vis.loaded) {
            ensure_headroom(vis_need_b);
            if (!runner_.vis.load(vision_path_, err)) {
                // Retry once after shedding additional expert VRAM if any remains
                if (!mod_.vram_exp_slabs.empty()) {
                    ensure_headroom(vis_need_b + (512ull << 20));
                    err.clear();
                }
                if (!runner_.vis.load(vision_path_, err)) {
                    runner_.vis.release();
                    if (!shed.empty()) {
                        mod_.restore_vram_experts_after_vision(shed);
                        drop_graphs();
                    }
                    return false;
                }
            }
        }
        int ntok = 0;
        bool ok = runner_.vis.encode_image_file(img.file, out_embeds, ntok, err);
        if (!ok && !mod_.vram_exp_slabs.empty()) {
            // Activations OOM on a very large image: shed one more slab and retry GPU encode
            ensure_headroom(512ull << 20);
            err.clear();
            ok = runner_.vis.encode_image_file(img.file, out_embeds, ntok, err);
        }
        const size_t used_after = ink_sycl::dev_bytes_allocated();
        const size_t free_after = gpu_mem > used_after ? (gpu_mem - used_after) : 0;
        const bool warm_keep = ok && shed.empty() && mod_.n_host_experts == 0 &&
                               free_after >= runner_.vis.weight_bytes + (1ull << 30);
        if (!ok || !warm_keep) {
            const double rel_mb = (double)runner_.vis.weight_bytes / 1048576.0;
            runner_.vis.release();
            if (!shed.empty()) {
                const size_t n_rest = shed.size();
                mod_.restore_vram_experts_after_vision(shed);
                drop_graphs();
                std::fprintf(stderr, "[ink_sycl_vis] elastic release (%.1f MiB freed, 0 MiB idle) + restored %zu expert slabs -> VRAM\n",
                             rel_mb, n_rest);
            } else {
                std::fprintf(stderr, "[ink_sycl_vis] elastic release (%.1f MiB freed, 0 MiB idle)\n", rel_mb);
            }
        }
        return ok;
    }

    bool selfcheck(std::string& err) override {
        ink_sycl::apply_gpu_index(pending_gpu_index_, pending_gpus_);
        if ((mod_.path.empty() && mod_.man.c.n_phys == 0) || runner_.mod == nullptr) {
            return selfcheck_device(err);
        }
        StepBatch b;
        b.push(0, 0, 1, true);
        std::vector<float> lg((size_t)mod_.man.c.vocab_unpadded);
        runner_.reset_slot(0);
        if (!forward_batch(b, lg.data(), nullptr, err)) return false;
        for (float v : lg) {
            if (!std::isfinite(v)) { err = "sycl selfcheck produced non-finite logits"; return false; }
        }
        runner_.reset_slot(0);
        return true;
    }

    bool selfcheck_device(std::string& err) {
        constexpr int N = 32, K = 64, M = 2;
        std::vector<float> w((size_t)N * K), x((size_t)M * K);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin((float)(i % 97)) * 0.5f - 0.25f;
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos((float)(i % 89)) * 0.5f;
        float* wd = sycl::malloc_device<float>(w.size(), ink_sycl::Q());
        float* xd = sycl::malloc_device<float>(x.size(), ink_sycl::Q());
        float* yd = sycl::malloc_device<float>((size_t)M * N, ink_sycl::Q());
        if (!wd || !xd || !yd) {
            if (wd) sycl::free(wd, ink_sycl::Q());
            if (xd) sycl::free(xd, ink_sycl::Q());
            if (yd) sycl::free(yd, ink_sycl::Q());
            err = "sycl selfcheck: device USM allocation failed";
            return false;
        }
        ink_sycl::h2d_sync(wd, w.data(), w.size() * sizeof(float));
        ink_sycl::h2d_sync(xd, x.data(), x.size() * sizeof(float));
        ink_sycl::dzero(yd, (size_t)M * N * sizeof(float));
        ink_sycl::k_linear_f32_sg16(wd, N, K, xd, yd, M);
        std::vector<float> y((size_t)M * N, 0.0f);
        ink_sycl::d2h(y.data(), yd, y.size() * sizeof(float));
        ink_sycl::wait();
        sycl::free(wd, ink_sycl::Q());
        sycl::free(xd, ink_sycl::Q());
        sycl::free(yd, ink_sycl::Q());
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) ref += w[(size_t)n * K + k] * x[(size_t)m * K + k];
                const float got = y[(size_t)m * N + n];
                if (!std::isfinite(got) || std::fabs(ref - got) > 1e-4f * std::max(1.0f, std::fabs(ref))) {
                    err = "sycl selfcheck F32 SG16 linear mismatch at (" + std::to_string(m) + "," + std::to_string(n) +
                          "): ref=" + std::to_string(ref) + " got=" + std::to_string(got);
                    return false;
                }
            }
        }
        return true;
    }

private:
    friend std::unique_ptr<InkBackend> make_sycl_backend(const BackendOpts* opts);
    ink_sycl::InkSyModel mod_;
    ink_sycl::InkSyRunner runner_;
    static constexpr int kMaxCkptSlots = 8;
    static constexpr size_t kMaxHostCkptBytes = 256ULL * 1024ULL * 1024ULL;
    struct PromptCkpt {
        bool valid = false;
        bool bf16_sc = false;
        int seq_len = 0;
        std::vector<std::vector<uint8_t>> sc_k, sc_v, sc_attn, sc_mlp;
        std::vector<std::vector<uint16_t>> swa_k, swa_v;
        std::vector<size_t> swa_start_idx, swa_keep;
        std::vector<float> frnn;
        ink_sycl::InkSyDFlash2::RingSnap df2_ring;
        void clear() {
            valid = false;
            bf16_sc = false;
            seq_len = 0;
            sc_k.clear(); sc_k.shrink_to_fit();
            sc_v.clear(); sc_v.shrink_to_fit();
            sc_attn.clear(); sc_attn.shrink_to_fit();
            sc_mlp.clear(); sc_mlp.shrink_to_fit();
            swa_k.clear(); swa_k.shrink_to_fit();
            swa_v.clear(); swa_v.shrink_to_fit();
            swa_start_idx.clear(); swa_keep.clear();
            frnn.clear(); frnn.shrink_to_fit();
            df2_ring.clear();
        }
    };
    std::vector<uint8_t> slot_used_;
    std::vector<PromptCkpt> prompt_ckpts_;
    std::vector<PromptCkpt> shared_ckpts_;
    int active_slots_ = 0;
    int effective_chunk_ = 0;
    bool draft_user_on_ = false;   // --draft on / STRATA_INK_DRAFTER=dflash2
    KvDtype kv_dtype_ = KvDtype::FP16;
    int pending_gpu_index_ = 0;
    int pending_gpus_ = 1;
    std::string vision_path_;
};

std::unique_ptr<InkBackend> make_sycl_backend(const BackendOpts* opts) {
    auto b = std::make_unique<SyclInkBackend>();
    if (opts) {
        b->pending_gpu_index_ = opts->gpu_index;
        b->pending_gpus_ = opts->gpus;
    }
    return b;
}

bool ink_sycl_is_battlemage(int gpu_index) {
    ink_sycl::apply_gpu_index(gpu_index, 1);
    return ink_sycl::is_bmg_gpu();
}

}  // namespace ink2
