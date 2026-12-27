#pragma once

#include "glimmer_protocol.hpp"
#include "glimmer_model.hpp"
#include "strata/core/unified_session_cache.hpp"

namespace strata::glimmer {

struct GlimmerRequest {
    const std::vector<int32_t>& ids;
    bool reuse;
    const std::function<int(int)>& clamp;
};

struct GlimmerRings { int64_t swa, draft, valid_from; };
using GlimmerSessions = core::UnifiedSessionCache<GlimmerRings, GlimmerRequest>;

template<class Engine, class RowBytes>
std::unique_ptr<GlimmerSessions> register_glimmer_sessions(Engine& e, RowBytes row_bytes) {
    using View = GlimmerSessions::View;
    const auto& cfg = e.model.cfg;
    const size_t global = row_bytes(e.global_kv_mode, cfg.n_kv, cfg.head_dim);
    const size_t window = row_bytes(e.swa_kv_mode, cfg.n_kv, cfg.head_dim);
    auto blocks = [&e, global, window](View v, auto visit) {
        auto& w = e.ws[0];
        const auto& model = e.model.cfg;
        const int64_t len = v.ids->size();
        const int64_t swa = v.state.swa > 0 ? e.target_swa_alloc_cap : std::min<int64_t>(len, e.target_swa_alloc_cap);
        for (int l = 0; l < model.n_layers; ++l) {
            const bool full = model.sw_pattern[l] == 0;
            const size_t bytes = full ? size_t(len) * global : size_t(swa) * window;
            if ((full ? e.global_kv_mode : e.swa_kv_mode) == KvMode::Fp16) {
                visit(w.cache_k[l], bytes);
                visit(w.cache_v[l], bytes);
            } else {
                visit(w.cache_k8[l], bytes);
                visit(w.cache_v8[l], bytes);
            }
        }
        const auto& draft = e.model.df_cfg;
        if (!draft.enabled) return;
        const int64_t rows = v.state.draft > 0 ? e.draft_kv_alloc_cap : std::min<int64_t>(len, e.draft_kv_alloc_cap);
        const size_t bytes = size_t(rows) * draft.n_kv * draft.head_dim * sizeof(__half);
        for (int l = 0; l < draft.n_layers; ++l) {
            visit(w.df_cache_k[l], bytes);
            visit(w.df_cache_v[l], bytes);
        }
    };
    auto sync = [&e] {
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(e.ws[0].stream));
    };
    GlimmerSessions::Callbacks cb;
    cb.live = [&e] {
        return View{e.kv_corrupted ? nullptr : &e.cached_prompt,
                    {e.target_swa_oldest, e.draft_kv_oldest, e.draft_kv_valid_from}};
    };
    cb.match = [&e](View v, const GlimmerRequest& r) {
        return match_target_prefix_ids(*v.ids, r.ids, r.reuse, r.clamp, e.target_sw_win,
                                       e.target_swa_ring_cap, v.state.swa);
    };
    cb.measure = [blocks](View v) {
        size_t bytes = 0;
        blocks(v, [&](void*, size_t n) { bytes += n; });
        return bytes;
    };
    cb.capture = [blocks, sync](View v, uint8_t* dst) {
        sync();
        blocks(v, [&](void* block, size_t n) {
            GLIMMER_CUDA_CHECK(cudaMemcpy(dst, block, n, cudaMemcpyDefault));
            dst += n;
        });
        return true;
    };
    cb.restore = [&e, blocks, sync](View v, const uint8_t* src) {
        sync();
        e.kv_corrupted = true;
        blocks(v, [&](void* block, size_t n) {
            GLIMMER_CUDA_CHECK(cudaMemcpy(block, src, n, cudaMemcpyDefault));
            src += n;
        });
        e.cached_prompt = *v.ids;
        e.target_swa_oldest = v.state.swa;
        e.draft_kv_oldest = v.state.draft;
        e.draft_kv_valid_from = v.state.valid_from;
        e.kv_valid_end = static_cast<int>(v.ids->size());
        e.kv_corrupted = false;
    };
    cb.same = [](View a, View b) { return *a.ids == *b.ids && a.state.swa == b.state.swa &&
                                    a.state.draft == b.state.draft && a.state.valid_from == b.state.valid_from; };
    const auto& options = e.options;
    const auto hash_str = [](const std::string& s) {
        uint64_t h = 14695981039346656037ull;
        for (unsigned char ch : s) h = (h ^ ch) * 1099511628211ull;
        return h;
    };
    const GlimmerSessions::Identity identity{
        hash_str(options.target_gguf) ^ hash_str(options.draft_gguf),
        uint64_t(options.max_context) * 1000003ull + uint64_t(e.global_kv_mode) * 131 + uint64_t(e.swa_kv_mode)};
    return std::make_unique<GlimmerSessions>(options, identity, std::move(cb),
        [](const GlimmerRings& r) {
            return core::SessionLayout{uint64_t(r.swa), uint64_t(r.draft), uint64_t(r.valid_from)};
        });
}
} // namespace strata::glimmer
