#pragma once

// Included after NCX's checkpoint and GPU copy routines in ncx_serve.inc.
// The serve loop owns the live state and outlives all synchronous callbacks.
class NcxCacheAdapter {
    struct Request {
        const std::vector<int>& ids;
        const std::vector<uint64_t>& hashes;
        const std::vector<uint64_t>& sizes;
        size_t current;
    };
    using Sessions = strata::core::UnifiedSessionCache<std::shared_ptr<NcxParkedConv>, Request>;
    using View = Sessions::View;
    std::vector<int> live_ids;
    bool restored = false;
    size_t restored_bytes = 0;
    std::unique_ptr<Sessions> sessions;

    static const NcxCkpt* checkpoint(const NcxParkedConv& state, size_t length) {
        for (const auto& c : state.ckpts)
            if (c.toks.size() == length) return &c;
        return nullptr;
    }

public:
    // Keep the selected state alive through image validation and checkpoint
    // installation, even when parking the outgoing chat replaces its slot.
    class Hit {
        friend class NcxCacheAdapter;
        Sessions::Selection selection;
        std::shared_ptr<NcxParkedConv> state;
    public:
        NcxParkedConv* snapshot() const { return state.get(); }
        const NcxCkpt* matched() const {
            return state ? checkpoint(*state, selection.matched()) : nullptr;
        }
    };

    NcxCacheAdapter(const NcxCacheAdapter&) = delete;
    NcxCacheAdapter& operator=(const NcxCacheAdapter&) = delete;

    template<class ImagesAtPos>
    NcxCacheAdapter(const strata::core::SessionCacheOptions& options, int conv_cache_slots,
                    int conv_min_tokens, Engine& e, const std::vector<int>& live,
                    const std::vector<NcxCkpt>& cks, const int& live_prompt_len,
                    ImagesAtPos& imgs_at_pos) {
        size_t row = 0;
        for (const auto& l : e.L) if (l.mixer == 2) row += ncx_dsa_kv_layer_bytes(e, 1);
        Sessions::Callbacks cb;
        cb.slots = conv_cache_slots;
        cb.minimum_gain = 1; // NCX accepts any checkpoint longer than the live hit.
        cb.live = [this, &e, &live, &imgs_at_pos]() -> View {
            if (e.pos <= 0 || live.size() < size_t(e.pos)) return {};
            auto p = std::make_shared<NcxParkedConv>();
            if (!imgs_at_pos(e.pos, p->imgs)) return {};
            live_ids.assign(live.begin(), live.begin() + e.pos);
            return {&live_ids, std::move(p)};
        };
        cb.same = [](View a, View b) {
            return a.state->imgs.size() == b.state->imgs.size() &&
                   ncx_imgs_match_live(a.state->imgs, b.state->imgs);
        };
        cb.supersedes = [](View fresh, View old) {
            auto prefix = [&](size_t n) {
                return n && n < fresh.ids->size() && n <= old.ids->size() &&
                       ncx_lcp(*old.ids, *fresh.ids, n) == n;
            };
            return (prefix(old.ids->size()) || prefix(old.state->prompt_len)) &&
                   ncx_imgs_match_live(old.state->imgs, fresh.state->imgs);
        };
        cb.match = [](View v, const Request& r) {
            if (!v.state->saved_len) return r.current;
            size_t longest = 0;
            for (const auto& c : v.state->ckpts) {
                const size_t n = c.toks.size();
                if (n > longest && n < r.ids.size() && ncx_lcp(c.toks, r.ids, n) == n &&
                    ncx_imgs_prefix_match(c.imgs, r.hashes, r.sizes)) longest = n;
            }
            return longest;
        };
        cb.measure = [row](View v) { return row * v.ids->size(); };
        cb.metadata = [&e, &live, &cks, row](View v) {
            const auto images = v.state->imgs.capacity() * sizeof(NcxImgSig);
            return sizeof(NcxParkedConv) + images + (cks.size() + 1) * (sizeof(NcxCkpt) + images) +
                   ncx_park_need_bytes(e, e.pos, live, v.state->imgs, cks) - row * v.ids->size();
        };
        cb.capture = [&e, &live, &cks, &live_prompt_len](View v, uint8_t* kv) {
            auto& p = *v.state;
            p.ckpts.reserve(cks.size() + 1);
            ncx_park_save(e, p, live, p.imgs, cks, kv);
            p.prompt_len = live_prompt_len > 0 && live_prompt_len <= p.saved_len ? live_prompt_len : p.saved_len;
            return true;
        };
        cb.restore = [this, &e](View v, const uint8_t* kv) {
            const auto* ck = checkpoint(*v.state, v.matched);
            restored = ck && ncx_park_restore(e, *v.state, *ck, restored_bytes, kv);
        };
        strata::core::SessionFileIdentity identity;
        identity.model = std::hash<std::string>{}(e.pack.path) ^ e.pack.size;
        identity.config = e.max_ctx;
        sessions = std::make_unique<Sessions>(options, identity, std::move(cb),
            [row, type=uint64_t(e.kv_type)](const auto& p) {
                return strata::core::SessionLayout{row, type, uint64_t(p->saved_len), uint64_t(p->mtp_w)};
            }, strata::core::probe_host_ram_budget, conv_min_tokens);
    }

    void park() { sessions->park(); }

    Hit select(const std::vector<int>& ids, const std::vector<uint64_t>& hashes,
               const std::vector<uint64_t>& sizes, const NcxCkpt* current) {
        Hit hit;
        hit.selection = sessions->select({ids, hashes, sizes, current ? current->toks.size() : 0});
        if (hit.selection) hit.state = hit.selection.state();
        return hit;
    }

    bool restore(Hit& hit, size_t& bytes) {
        restored = false;
        restored_bytes = 0;
        if (!sessions->commit(std::move(hit.selection), true) || !restored) return false;
        bytes = restored_bytes;
        return true;
    }
};
