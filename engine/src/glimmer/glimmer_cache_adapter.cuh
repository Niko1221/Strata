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
            if (full && e.kv_headmajor_fp16) {
                // Each head has max_ctx rows allocated, but only len rows are live.
                const size_t stride = size_t(e.max_ctx) * model.head_dim;
                for (int h = 0; h < model.n_kv; ++h) {
                    visit(w.cache_k[l] + h * stride, size_t(len) * model.head_dim * sizeof(__half));
                    visit(w.cache_v[l] + h * stride, size_t(len) * model.head_dim * sizeof(__half));
                }
            } else if ((full ? e.global_kv_mode : e.swa_kv_mode) == KvMode::Fp16) {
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
    cb.key = [](View v) {
        return GlimmerSessions::Key{{uint64_t(v.state.swa), uint64_t(v.state.draft), uint64_t(v.state.valid_from)}};
    };
    cb.match = [&e](View v, const GlimmerRequest& r) {
        return match_target_prefix_ids(*v.ids, r.ids, r.reuse, r.clamp, e.target_sw_win,
                                       e.target_swa_ring_cap, v.state.swa);
    };
    cb.size = [blocks, key=cb.key](View v) {
        size_t bytes = 0;
        blocks(v, [&](void*, size_t n) { bytes += n; });
        return GlimmerSessions::Size{bytes, 0, key(v).words};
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
        e.clear_swa_checkpoints();
        e.cached_prompt = *v.ids;
        e.target_swa_oldest = v.state.swa;
        e.draft_kv_oldest = v.state.draft;
        e.draft_kv_valid_from = v.state.valid_from;
        e.kv_valid_end = static_cast<int>(v.ids->size());
        e.kv_corrupted = false;
    };
    const auto& options = e.options;
    const auto hash_str = [](const std::string& s) {
        uint64_t h = 14695981039346656037ull;
        for (unsigned char ch : s) h = (h ^ ch) * 1099511628211ull;
        return h;
    };
    GlimmerSessions::Identity identity{
        hash_str(options.target_gguf) ^ hash_str(options.draft_gguf),
        uint64_t(options.max_context) * 1000003ull + uint64_t(e.global_kv_mode) * 131 + uint64_t(e.swa_kv_mode)};
    if (options.use_spill()) {
        cb.slots = options.conversation_cache_slots;
        cb.minimum_gain = 1;
    }
    if (options.conversation_spill_persist) {
        auto key = core::session_file_key(options.target_gguf, 0x474c494d0001ull);
        key = core::session_file_key(options.draft_gguf, key);
        identity.model = core::session_file_key(options.mmproj_path, key);
        for (uint64_t v : {uint64_t(e.target_swa_alloc_cap), uint64_t(e.draft_kv_alloc_cap),
                           uint64_t(e.target_swa_ring_cap), uint64_t(e.target_sw_win),
                           uint64_t(e.model.df_cfg.enabled), uint64_t(options.vision_mode),
                           uint64_t(e.use_fp8_prefill), uint64_t(options.fast_exp2), uint64_t(e.draft_kv_ring_cap)})
            identity.config = (identity.config ^ v) * 1099511628211ull;
        if (e.kv_headmajor_fp16) identity.config ^= 0x484541444d414a31ull;
        identity.config = core::session_version_key(identity.config, GLIMMER_VERSION);
        identity.layout_family = 1;
        cb.archive = [limit=e.max_ctx](core::SessionArchive& ar, const GlimmerSessions::Tokens& ids, GlimmerRings& r) {
            const auto len = int64_t(ids.size());
            return len > 0 && len <= limit && ar.number(r.swa) && ar.number(r.draft) && ar.number(r.valid_from) &&
                   r.swa >= 0 && r.swa <= len && r.draft >= 0 && r.draft <= len &&
                   r.valid_from >= 0 && r.valid_from <= len;
        };
    }
    return std::make_unique<GlimmerSessions>(options, identity, std::move(cb),
                                             options.use_spill() ? options.conversation_cache_min_tokens : 1024);
}
} // namespace strata::glimmer
