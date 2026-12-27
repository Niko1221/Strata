#pragma once

#include "glimmer_host_pool.hpp"
#include "glimmer_protocol.hpp"
#include "glimmer_model.hpp"
#include "strata/core/unified_session_cache.hpp"
#include "strata/core/snapshot_store.hpp"
#include <cstring>
#include <fstream>

namespace strata::glimmer {

struct GlimmerRings { int64_t swa, draft, valid_from; };
struct GlimmerRequest {
    const std::vector<int32_t>& ids;
    bool reuse;
    const std::function<int(int)>& clamp;
};

struct GlimmerImage {
    std::vector<int32_t> ids;
    GlimmerRings rings{};
    std::vector<uint8_t> payload;
    uint64_t payload_len = 0;
};

struct GlimmerProvider {
    static constexpr uint64_t format_id = 21;
    using Image = GlimmerImage;
    struct ReadLimits { bool index_only = false; };
    struct WriteOptions {};
    static core::SnapshotIndex index(const GlimmerImage& c) {
        core::SnapshotIndex s;
        s.live.ids = c.ids;
        return s;
    }
    static bool matches(const GlimmerImage& c, const core::SnapshotIndex& s) { return index(c) == s; }
    static size_t resident_bytes(const GlimmerImage& c) { return c.payload.size(); }
    static uint64_t encoded_bytes(const GlimmerImage& c) {
        return 8 * 6 + 3 * 8 + 8 + 8 + uint64_t(c.ids.size()) * 4 + c.payload.size();
    }
    static uint64_t checksum(const uint8_t* p, size_t n) {
        uint64_t sum = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) sum = (sum ^ p[i]) * 1099511628211ull;
        return sum;
    }
    static void put_pod(std::ofstream& out, uint64_t v) {
        out.write(reinterpret_cast<const char*>(&v), 8);
    }
    static bool write(const std::string& path, const GlimmerImage& c, core::SessionFileIdentity id, size_t& n,
                      std::string& error, WriteOptions, core::SessionStatus* = nullptr) {
        std::ofstream out(path, std::ios::binary);
        if (!out) { error = "cannot open Glimmer snapshot file"; return false; }
        put_pod(out, 0x47504d4c4c4d4f53ull);
        put_pod(out, id.model);
        put_pod(out, id.config);
        put_pod(out, uint64_t(c.rings.swa));
        put_pod(out, uint64_t(c.rings.draft));
        put_pod(out, uint64_t(c.rings.valid_from));
        put_pod(out, uint64_t(c.ids.size()));
        put_pod(out, c.payload.size());
        put_pod(out, checksum(c.payload.data(), c.payload.size()));
        if (!c.ids.empty()) out.write(reinterpret_cast<const char*>(c.ids.data()), c.ids.size() * 4);
        if (!c.payload.empty()) out.write(reinterpret_cast<const char*>(c.payload.data()), c.payload.size());
        out.close();
        if (!out) { error = "Glimmer snapshot write failed"; return false; }
        n = encoded_bytes(c);
        return true;
    }
    static bool read(const std::string& path, core::SessionFileIdentity id, GlimmerImage& c, size_t& n,
                     std::string& error, ReadLimits limits, core::SessionStatus* status = nullptr) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { error = "cannot open Glimmer snapshot file"; if (status) status->error = core::SessionError::io; return false; }
        uint64_t magic, model, config, swa, draft, valid_from, count, payload_len, sum;
        auto get = [&](uint64_t& v) { return bool(in.read(reinterpret_cast<char*>(&v), 8)); };
        if (!get(magic) || !get(model) || !get(config) || !get(swa) || !get(draft) || !get(valid_from) ||
            !get(count) || !get(payload_len) || !get(sum)) {
            error = "truncated Glimmer snapshot header"; if (status) status->error = core::SessionError::invalid; return false;
        }
        if (magic != 0x47504d4c4c4d4f53ull || model != id.model || config != id.config) {
            error = "Glimmer snapshot identity mismatch"; if (status) status->error = core::SessionError::invalid; return false;
        }
        c.ids.assign(count, 0);
        if (count && !in.read(reinterpret_cast<char*>(c.ids.data()), count * 4)) {
            error = "truncated Glimmer snapshot ids"; if (status) status->error = core::SessionError::invalid; return false;
        }
        c.rings = {int64_t(swa), int64_t(draft), int64_t(valid_from)};
        c.payload_len = payload_len;
        c.payload.clear();
        if (!limits.index_only) {
            c.payload.resize(payload_len);
            if (payload_len && !in.read(reinterpret_cast<char*>(c.payload.data()), payload_len)) {
                error = "truncated Glimmer snapshot payload"; if (status) status->error = core::SessionError::invalid; return false;
            }
            if (checksum(c.payload.data(), payload_len) != sum) {
                error = "Glimmer snapshot checksum mismatch"; if (status) status->error = core::SessionError::invalid; return false;
            }
        }
        n = 8 * 6 + 3 * 8 + 8 + 8 + count * 4 + payload_len;
        return true;
    }
};

using GlimmerStore = core::SnapshotStore<GlimmerProvider>;

// Registered once per engine. The callbacks borrow the owning engine and run
// only on its serving thread. The SSD worker sees host bytes only.
class GlimmerSessions {
public:
    using View = core::UnifiedSessionCache<GlimmerRings, GlimmerRequest>::View;
    using Uce = core::UnifiedSessionCache<GlimmerRings, GlimmerRequest>;
    template<class Engine, class RowBytes>
    GlimmerSessions(Engine& e, RowBytes row_bytes) { init(e, row_bytes); }
    ~GlimmerSessions() { if (store_open_) store_.close(); }
    bool park() { return uce_ && uce_->park(); }
    bool resume(const GlimmerRequest& r) { return uce_ && uce_->resume(r); }

private:
    GlimmerStore store_;
    std::optional<Uce> uce_;
    core::SessionFileIdentity identity_;
    bool store_open_ = false;
    std::shared_ptr<size_t> pending_len_ = std::make_shared<size_t>(0);

    static uint64_t hash_str(const std::string& s) {
        uint64_t h = 14695981039346656037ull;
        for (unsigned char ch : s) h = (h ^ ch) * 1099511628211ull;
        return h;
    }

    template<class Engine, class RowBytes> void init(Engine& e, RowBytes row_bytes) {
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
        typename Uce::Callbacks cb;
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
        cb.capture = [blocks, sync, this](View v, uint8_t* dst) {
            sync();
            size_t total = 0;
            blocks(v, [&](void* block, size_t n) {
                GLIMMER_CUDA_CHECK(cudaMemcpy(dst, block, n, cudaMemcpyDefault));
                dst += n;
                total += n;
            });
            *pending_len_ = total;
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
        cb.metadata = [](View) { return sizeof(GlimmerRings); };
        cb.same = [](View a, View b) { return *a.ids == *b.ids && a.state.swa == b.state.swa &&
                                        a.state.draft == b.state.draft && a.state.valid_from == b.state.valid_from; };
        const auto& options = e.options;
        const uint64_t floor = uint64_t(options.conversation_cache_min_free_mib) << 20;
        auto admit = [floor](size_t n) { return probe_host_ram_budget().usable_budget_bytes >= floor + n; };
        const size_t disk = size_t(options.conversation_cache_disk_mib) << 20;
        uce_.emplace(size_t(options.conversation_cache_mib) << 20, 1024, std::move(cb), admit, std::filesystem::path{}, 0);
        identity_ = {hash_str(options.target_gguf) ^ hash_str(options.draft_gguf),
                     uint64_t(options.max_context) * 1000003ull + uint64_t(e.global_kv_mode) * 131 + uint64_t(e.swa_kv_mode)};
        if (!disk || options.conversation_cache_dir.empty()) return;
        std::string error;
        if (!store_.open(options.conversation_cache_dir, disk, error)) {
            std::fprintf(stderr, "[glimmer] SSD cache disabled: %s\n", error.c_str());
            return;
        }
        store_open_ = true;
        uce_->configure(0, disk, false, [this](View v) -> typename Uce::Backing {
            auto serial = std::make_shared<uint64_t>(0);
            auto img = GlimmerImage{};
            img.ids = *v.ids;
            img.rings = v.state;
            img.payload_len = *pending_len_;
            const uint64_t bytes = 8 * 6 + 3 * 8 + 8 + 8 + uint64_t(img.ids.size()) * 4 + img.payload_len;
            return {bytes, [this, img, serial](const uint8_t* data) {
                auto copy = img;
                copy.payload.assign(data, data + copy.payload_len);
                std::string error;
                return store_.put(copy, identity_, error, serial.get());
            }, [this, serial](uint8_t* data) {
                GlimmerImage out;
                std::string error;
                return store_.take_serial(*serial, identity_, {}, out, error) && out.payload.size() == out.payload_len &&
                       std::memcpy(data, out.payload.data(), out.payload.size());
            }, [this, serial]() { return store_.drop_serial(*serial); }};
        }, admit);
        for (size_t i = 0; i < store_.size(); ++i) {
            const auto entry = store_.entry(i);
            GlimmerImage img;
            std::string error;
            if (!store_.take_serial(entry.serial, identity_, GlimmerProvider::ReadLimits{true}, img, error)) continue;
            typename Uce::Backing backing{0, {}, [this, serial = entry.serial](uint8_t* data) {
                GlimmerImage out;
                std::string error;
                return store_.take_serial(serial, identity_, {}, out, error) && out.payload.size() == out.payload_len &&
                       std::memcpy(data, out.payload.data(), out.payload.size());
            }, {}};
            uce_->adopt(View{&img.ids, img.rings}, img.payload_len, std::move(backing));
        }
    }
};

template<class Engine, class RowBytes>
std::unique_ptr<GlimmerSessions> register_glimmer_sessions(Engine& e, RowBytes row_bytes) {
    return std::make_unique<GlimmerSessions>(e, row_bytes);
}
} // namespace strata::glimmer
