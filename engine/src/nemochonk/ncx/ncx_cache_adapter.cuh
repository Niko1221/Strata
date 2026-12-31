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
    std::function<Sessions::View()> session_view;
    bool restored = false;
    size_t restored_bytes = 0;
    std::vector<NcxCkpt> resumed; // checkpoints up to the restored one, with their GDP blobs
    std::unique_ptr<Sessions> sessions;

    static const NcxCkpt* checkpoint(const NcxParkedConv& state, size_t length) {
        for (const auto& c : state.ckpts)
            if (c.toks.size() == length) return &c;
        return nullptr;
    }

public:
    using View = Sessions::View;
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
    NcxCacheAdapter(const strata::core::SessionCacheOptions& options, uint64_t model_key, int conv_cache_slots,
                    int conv_min_tokens, Engine& e, const std::vector<int>& live,
                    const std::vector<NcxCkpt>& cks, const int& live_prompt_len,
                    ImagesAtPos& imgs_at_pos) {
        size_t row = 0;
        for (const auto& l : e.L) if (l.mixer == 2) row += ncx_dsa_kv_layer_bytes(e, 1);
        // Payload: DSA rows for every token, then one GDP blob per checkpoint.
        size_t gdp_bytes = 0;
        for (const auto& l : e.L) if (l.mixer == 1) gdp_bytes += ncx_ckpt_layer_bytes();
        const size_t gdp = gdp_bytes;
        Sessions::Callbacks cb;
        cb.slots = conv_cache_slots;
        cb.minimum_gain = 1; // NCX accepts any checkpoint longer than the live hit.
        session_view = [&e, &live, &imgs_at_pos, ids=Sessions::Tokens{}]() mutable -> View {
            if (e.pos <= 0 || live.size() < size_t(e.pos)) return {};
            auto p = std::make_shared<NcxParkedConv>();
            if (!imgs_at_pos(e.pos, p->imgs)) return {};
            ids.assign(live.begin(), live.begin() + e.pos);
            return {&ids, std::move(p)};
        };
        cb.key = [](View v) {
            Sessions::Key key;
            for (const auto& im : v.state->imgs) {
                key.append(im.hash);
                key.append(im.bytes);
                key.append(uint64_t(im.n_tokens));
            }
            return key;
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
        cb.size = [&e, &live, &cks, row, gdp, persist=options.conversation_spill_persist](View v) {
            const auto& p = *v.state;
            size_t count = p.recovery_count ? p.recovery_count : p.ckpts.size();
            size_t metadata = 0;
            // Historical descriptors never consult the live checkpoint list.
            if (!p.saved_len) {
                const size_t len = v.ids->size();
                const auto images = p.imgs.capacity() * sizeof(NcxImgSig);
                bool has_end = false;
                size_t tokens = len;
                count = 0;
                for (const auto& c : cks) {
                    if (!ncx_ckpt_parks(c, int(len), live, p.imgs)) continue;
                    ++count;
                    tokens += c.toks.size();
                    has_end |= c.toks.size() == len;
                }
                if (!has_end) { ++count; tokens += len; }
                metadata = sizeof(NcxParkedConv) + images + (cks.size() + 1) * (sizeof(NcxCkpt) + images + size_t(H) * 2) +
                           tokens * sizeof(int) + ncx_mtp_ring_bytes(e);
                if (persist) metadata += strata::core::SessionArchive::recovery_footer + 32 + 20 * p.imgs.size();
            }
            return Sessions::Size{row * v.ids->size() + gdp * count, metadata,
                {row, uint64_t(e.kv_type), uint64_t(p.saved_len), uint64_t(p.mtp_w), uint64_t(gdp), uint64_t(count)}};
        };
        cb.capture = [&e, &live, &cks, &live_prompt_len](View v, uint8_t* kv) {
            auto& p = *v.state;
            p.ckpts.reserve(cks.size() + 1);
            const auto images = p.imgs; // ncx_park_save assigns p.imgs
            ncx_park_save(e, p, live, images, cks, kv, v.mapped);
            p.prompt_len = live_prompt_len > 0 && live_prompt_len <= p.saved_len ? live_prompt_len : p.saved_len;
            return true;
        };
        cb.restore = [this, &e, row, gdp](View v, const uint8_t* kv) {
            resumed.clear();
            const uint8_t* blob = kv + row * v.ids->size() + gdp * v.state->recovery_index;
            for (const auto& c : v.state->ckpts) {
                if (c.toks.size() <= v.matched) {
                    resumed.push_back(c);
                    resumed.back().blob.assign(blob, blob + gdp);
                }
                blob += gdp;
            }
            for (const auto& c : resumed)
                if (c.toks.size() == v.matched) restored = ncx_park_restore(e, *v.state, c, restored_bytes, kv, v.mapped);
        };
        strata::core::SessionFileIdentity identity;
        identity.model = std::hash<std::string>{}(e.pack.path) ^ e.pack.size;
        identity.config = e.max_ctx;
        if (options.conversation_spill_persist) {
            identity.model = model_key;
            identity.config = strata::core::session_version_key(identity.config, NCX_VERSION);
            identity.layout_family = 3; // 2 kept the GDP blobs in the descriptor
            const auto ring = ncx_mtp_ring_bytes(e);
            for (uint64_t v : {uint64_t(row), uint64_t(e.kv_type), uint64_t(gdp_bytes), uint64_t(ring),
                               uint64_t(e.sm120_kv_planar), uint64_t(e.sm120_idx_on),
                               uint64_t(H), uint64_t(e.vision_loaded_gpu)})
                identity.config = (identity.config ^ v) * 1099511628211ull;
            // Preserve only the terminal recurrent state location and image identity.
            // The normal restore path verifies KV/GDP and starts with a cold MTP ring.
            cb.recovery = [limit=e.max_ctx, width=e.mtp.W_mtp, row, gdp](
                    strata::core::SessionArchive& ar, const Sessions::Tokens& ids,
                    std::shared_ptr<NcxParkedConv>& state) {
                if (ids.empty() || ids.size() > size_t(limit) || !gdp) return false;
                if (ar.reading()) state = std::make_shared<NcxParkedConv>();
                auto& p = *state;
                uint32_t version = 1;
                uint64_t count = p.ckpts.size(), index = 0, images = p.imgs.size();
                if (!ar.reading())
                    while (index < count && p.ckpts[index].toks.size() != ids.size()) ++index;
                if (!ar.number(version) || version != 1 || !ar.number(count) || !ar.number(index) ||
                    index >= count || count > (SIZE_MAX - row * ids.size()) / gdp ||
                    !ar.number(p.mtp_w) || (p.mtp_w && p.mtp_w != width) ||
                    !ar.number(images) || images > ids.size() || images > ar.left() / 20) return false;
                if (ar.reading()) p.imgs.resize(images);
                size_t total = 0;
                for (auto& im : p.imgs) {
                    if (!ar.number(im.hash) || !ar.number(im.bytes) || !ar.number(im.n_tokens) ||
                        !im.bytes || im.n_tokens <= 0 || size_t(im.n_tokens) > ids.size() - total) return false;
                    total += im.n_tokens;
                }
                if (total != size_t(std::count(ids.begin(), ids.end(), 10))) return false;
                if (ar.reading()) {
                    p.saved_len = p.prompt_len = int(ids.size());
                    p.toks = ids;
                    p.recovery_count = count;
                    p.recovery_index = index;
                    auto& end = p.ckpts.emplace_back();
                    end.toks = ids;
                    end.imgs = p.imgs;
                }
                return true;
            };
            cb.archive = [ring, limit=e.max_ctx, width=e.mtp.W_mtp](
                    strata::core::SessionArchive& ar, const Sessions::Tokens& ids,
                    std::shared_ptr<NcxParkedConv>& state) {
                if (ids.empty() || ids.size() > size_t(limit)) return false;
                if (ar.reading()) state = std::make_shared<NcxParkedConv>();
                auto& p = *state;
                if (!ar.number(p.saved_len) || p.saved_len != int(ids.size()) ||
                    !ar.number(p.prompt_len) || p.prompt_len < 0 || p.prompt_len > p.saved_len ||
                    !ar.number(p.mtp_mpos) || !ar.number(p.mtp_mpos_lo) ||
                    !ar.number(p.mtp_ring_max) || !ar.number(p.mtp_w)) return false;
                // An empty window (mpos_lo == mpos: a stop in the middle of a long read) has no written cells.
                if (p.mtp_w && (!ring || p.mtp_w != width || p.mtp_mpos != p.saved_len - 1 ||
                    p.mtp_mpos_lo < 0 || p.mtp_mpos_lo > p.mtp_mpos ||
                    (p.mtp_ring_max < p.mtp_mpos && p.mtp_mpos_lo != p.mtp_mpos) || p.mtp_ring_max > limit)) return false;
                if (!ar.array(p.toks, ids.size()) || p.toks != ids ||
                    !ar.array(p.mtp_ring, p.mtp_w ? ring : 0)) return false;
                auto images = [&](auto& imgs, const auto& toks) {
                    uint64_t count = imgs.size();
                    if (!ar.number(count) || count > toks.size() || count > ar.left() / 20) return false;
                    if (ar.reading()) imgs.resize(count);
                    size_t total = 0;
                    for (auto& im : imgs) {
                        if (!ar.number(im.hash) || !ar.number(im.bytes) || !ar.number(im.n_tokens) ||
                            !im.bytes || im.n_tokens <= 0 || size_t(im.n_tokens) > toks.size() - total) return false;
                        total += im.n_tokens;
                    }
                    return total == size_t(std::count(toks.begin(), toks.end(), 10));
                };
                if (!images(p.imgs, p.toks)) return false;
                uint64_t count = p.ckpts.size();
                if (!ar.number(count) || !count || count > ar.left() / 12) return false;
                if (ar.reading()) p.ckpts.resize(count);
                bool end = false;
                for (auto& c : p.ckpts) {
                    uint64_t len = c.toks.size();
                    uint32_t mtp = c.mtp_ok;
                    if (!ar.number(len) || !len || len > ids.size() || !ar.number(mtp) || mtp > 1 ||
                        (mtp && !p.mtp_w) || !ar.array(c.toks, len) ||
                        !std::equal(c.toks.begin(), c.toks.end(), ids.begin()) ||
                        !images(c.imgs, c.toks) || !ncx_imgs_match_live(c.imgs, p.imgs) ||
                        !ar.array(c.hprev, mtp ? H : 0)) return false;
                    if (ar.reading()) c.mtp_ok = mtp;
                    end |= len == ids.size();
                }
                return end;
            };
        }
        sessions = std::make_unique<Sessions>(options, identity, std::move(cb), conv_min_tokens);
    }

    void park() { sessions->put(session_view()); }
    bool idle() { return sessions->persistent() && sessions->idle(session_view()); }
    void stop() { if (sessions->persistent()) sessions->stop(session_view()); }
    void saw_prompt(int tokens, double ms) { sessions->saw_prompt(tokens, ms); }

    Hit select(const std::vector<int>& ids, const std::vector<uint64_t>& hashes,
               const std::vector<uint64_t>& sizes, const NcxCkpt* current) {
        Hit hit;
        hit.selection = sessions->select({ids, hashes, sizes, current ? current->toks.size() : 0}, session_view());
        if (hit.selection) hit.state = hit.selection.state();
        return hit;
    }

    std::vector<NcxCkpt> take_checkpoints() { return std::move(resumed); }

    bool restore(Hit& hit, size_t& bytes) {
        restored = false;
        restored_bytes = 0;
        if (!sessions->commit(std::move(hit.selection), session_view(), true) || !restored) return false;
        bytes = restored_bytes;
        return true;
    }
};
