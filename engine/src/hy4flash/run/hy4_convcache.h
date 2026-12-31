// hy4_convcache.h - RAM + optional SSD conversation cache for `strata-hy4 --serve`:
//   - RAM part (init_ram): always prepares the SWA ring checkpoint buffer for resident rewind even when no SSD folder is set,
//     plus safe free-RAM in-memory conversation parking (off below 2.5 GiB free RAM).
//   - SSD part (init): parks and restores conversations on disk when `--conversation-cache-dir` is configured.
//   - Stable entry IDs (`Pick::id`) + eviction protection (`protect_id`) guarantee parking/eviction can never shift indices
//     and restore the wrong chat.
// Portable across Linux and Windows (HIP and CUDA).
#pragma once
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "hy4_graph.hip.h"

#if defined(HY4_CUDA) && HY4_CUDA && !defined(hipMemcpyDefault)
#define hipMemcpyDefault cudaMemcpyDefault
#endif

namespace hy4 {

struct CcHeader {
    char magic[8];          // "H4CC0001" (FP16 KV) or "H4CC0002" (kv_q8 in pad[0])
    uint32_t hdr_bytes;     // 512
    int32_t n_layers, ring, window, ntok, nring;
    int32_t ring_pos[2];    // position each ring set was taken at (set 0 = ntok)
    uint64_t swa_mask;      // bit l = layer l is a sliding-window layer
    uint64_t model_bytes;   // model file size (with model[]: model identity)
    char model[256];
    uint8_t kv_q8;          // 0 = FP16 (1152 B/row), 1 = Q8 (MLA_ROW_Q8_BYTES/row)
    uint8_t pad[512 - 8 - 4 - 4 * 5 - 4 * 2 - 8 - 8 - 256 - 1];
};
static_assert(sizeof(CcHeader) == 512, "CcHeader is 512 bytes");

struct CcEntry {
    uint64_t id = 0;        // stable monotonic ID (never shifts when ents_ mutates)
    bool in_ram = false;    // true = payload sits in ram_blob (no SSD dir needed)
    std::string path;       // SSD path when !in_ram; synthetic key label when in_ram
    CcHeader h{};
    std::vector<int32_t> toks;
    std::vector<uint8_t> ram_blob;
    uint64_t bytes = 0;
    double used = 0;
};

class ConvCache {
public:
    bool on = false;         // true when conversation parking (RAM or SSD) is active
    bool rewind_on = false;  // true when resident RAM SWA-ring checkpoint rewind is active (no SSD dir required!)
    bool ssd_on = false;     // true when backed by an SSD directory
    bool ram_park_on = false;// true when backed by in-RAM parking (when !ssd_on and RAM headroom allows)
    std::string dir;
    uint64_t budget = 0;
    int min_tokens = 1024;
    int ck_pos = -1;       // prompt-end ring copy of the resident sequence
    int live_ring_min = 0; // #12174: monotonic surviving physical SWA ring floor across consecutive rewinds
    int ck_ring_min = 0;   // physical SWA ring floor captured alongside checkpoint()

    static constexpr size_t IVG_B = (size_t)256 * 2, POOL_B = (size_t)128 * 2;

    ConvCache() = default;
    ConvCache(const ConvCache&) = delete;
    ConvCache& operator=(const ConvCache&) = delete;
    ~ConvCache() { release_buffers(); }

    void release_buffers() {
        if (stg_) { (void)hipHostFree(stg_); stg_ = nullptr; }
        if (ckbuf_) { (void)hipHostFree(ckbuf_); ckbuf_ = nullptr; }
        ckbuf_vec_.clear();
        stg_vec_.clear();
        stg_bytes_ = 0;
    }

    // RAM-only initialization (Plan 2 G2 / L2): prepares SWA-ring rewind checkpoint buffer even when no SSD dir is set,
    // and optionally enables safe in-RAM conversation parking (automatically disabled below 2.5 GiB free RAM).
    bool init_ram(Runner& r, double ram_mib = -1.0, int min_tok = 1024, const std::string& model_path = "") {
        min_tokens = std::max(64, min_tok);
        if (!init_geometry_(r, model_path)) return false;
        if (!ensure_ckbuf_()) return false;
        rewind_on = true;

        // Auto-size RAM parking budget safely from live available RAM unless overridden.
        uint64_t ram_budget = 0;
        if (ram_mib >= 0.0) {
            ram_budget = (uint64_t)(ram_mib * 1048576.0);
        } else if (const char* env_m = getenv("HY4_CONVCACHE_RAM_MIB")) {
            ram_budget = (uint64_t)(std::max(0.0, atof(env_m)) * 1048576.0);
        } else {
            const double free_gb = ram_avail_gb();
            if (free_gb >= 2.5) {
                const double usable_gb = std::max(0.0, std::min(8.0, std::min(free_gb - 2.5, 0.25 * free_gb)));
                ram_budget = (uint64_t)(usable_gb * 1073741824.0);
            }
        }
        if (ram_budget >= (64ull << 20)) {
            if (!ssd_on) {
                budget = ram_budget;
                ram_park_on = true;
                on = true;
                ensure_staging_(16ull << 20);
            }
        }
        fprintf(stderr, "[convcache] RAM rewind ready (ring %d, rewind up to %d tokens, ckbuf %.1f MiB)%s\n",
                ring_, rewind_limit(), ring_set_bytes() / 1048576.0,
                ram_park_on ? (", RAM parking up to " + std::to_string((int)(budget >> 20)) + " MiB").c_str() : "");
        return true;
    }

    // Full SSD initialization (and always prepares the RAM rewind part first so an empty/invalid dir never kills rewind).
    bool init(Runner& r, const std::string& d, double gib, int min_tok, const std::string& model_path) {
        dir = d;
        min_tokens = std::max(64, min_tok);
        if (!init_geometry_(r, model_path)) return false;
        if (!ensure_ckbuf_()) return false;
        rewind_on = true;
        if (dir.empty() || gib <= 0.0) {
            return init_ram(r, -1.0, min_tok, model_path);
        }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            fprintf(stderr, "[convcache] cannot create %s: keeping RAM rewind active\n", dir.c_str());
            return false;
        }
        budget = (uint64_t)(gib * 1073741824.0);
        ensure_staging_(STG);
        ssd_on = true;
        ram_park_on = false;
        on = true;
        scan();
        fprintf(stderr, "[convcache] %s: %zu parked conversation(s), %.2f of %.1f GiB, ring %d, rewind up to %d tokens, parks sequences of %d+ tokens\n",
                dir.c_str(), ents_.size(), total() / 1073741824.0, budget / 1073741824.0, ring_, rewind_limit(), min_tokens);
        return true;
    }

    int rewind_limit() const { return ring_ - window_ - 32; }

    void note_written(int end_pos) {
        if (ring_ > 0 && end_pos > ring_) live_ring_min = std::max(live_ring_min, end_pos - ring_);
    }

    void reset_live(int ring_min = 0) {
        live_ring_min = std::max(0, ring_min);
        ck_pos = -1;
        ck_ring_min = 0;
    }

    int start_for(int n, int P, int T0, int ring_min = 0) const {
        if (P <= 0) return -1;
        int s = std::min(std::min(n, P), T0 - 1);
        if (s <= 0 || P - s > rewind_limit()) return -1;
        // #12174: Never rewind to a position whose SWA predecessors [max(0, s - window_), s)
        // were already overwritten in the physical ring by an earlier longer turn.
        if (ring_min > 0 && s < ring_min + window_) return -1;
        return s;
    }

    void checkpoint(Runner& r, int pos) {
        if (!rewind_on || !ck_ptr_()) return;
        HCK(hipStreamSynchronize(r.st));
        uint8_t* dst = ck_ptr_();
        size_t off = 0;
        for (int l = 0; l < nl_; ++l)
            if (swa(l)) {
                HCK(hipMemcpy(dst + off, r.kcache[l], ring_b(), hipMemcpyDefault));
                off += ring_b();
            }
        ck_pos = pos;
        ck_ring_min = std::max(live_ring_min, (ring_ > 0 && pos > ring_) ? (pos - ring_) : 0);
    }

    void restore_checkpoint(Runner& r) {
        if (!rewind_on || !ck_ptr_()) return;
        HCK(hipStreamSynchronize(r.st));
        const uint8_t* src = ck_ptr_();
        size_t off = 0;
        for (int l = 0; l < nl_; ++l)
            if (swa(l)) {
                HCK(hipMemcpy(r.kcache[l], src + off, ring_b(), hipMemcpyDefault));
                off += ring_b();
            }
        live_ring_min = ck_ring_min;
    }

    struct Pick {
        int ent = -1, start = 0, set = -1;
        uint64_t id = 0;  // stable monotonic CcEntry::id (immune to ents_ erasures/evictions)
    };

    Pick best(const std::vector<int32_t>& ids) const {
        Pick p;
        const int T0 = (int)ids.size();
        for (size_t i = 0; i < ents_.size(); ++i) {
            const CcEntry& e = ents_[i];
            int n = common(e.toks.data(), e.h.ntok, ids);
            for (int k = 0; k < e.h.nring; ++k) {
                int s = start_for(n, e.h.ring_pos[k], T0);
                if (s > p.start) {
                    p.ent = (int)i;
                    p.start = s;
                    p.set = k;
                    p.id = e.id;
                }
            }
        }
        return p;
    }

    static int common(const int32_t* a, int na, const std::vector<int32_t>& b) {
        int n = std::min(na, (int)b.size()), i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }

    bool park(Runner& r, const std::vector<int32_t>& tok, int fwd, uint64_t protect_id = 0) {
        if (!on || fwd < min_tokens || (int)tok.size() < fwd) return false;
        const double t0 = now_s();
        HCK(hipDeviceSynchronize());
        CcEntry e;
        e.id = ++next_id_;
        CcHeader& h = e.h;
        memset(&h, 0, sizeof h);
        memcpy(h.magic, "H4CC0001", 8);
        h.hdr_bytes = sizeof(CcHeader);
        h.n_layers = nl_;
        h.ring = ring_;
        h.window = window_;
        h.ntok = fwd;
        h.swa_mask = swa_mask_;
        h.model_bytes = model_bytes_;
        h.kv_q8 = kv_q8_ ? 1 : 0;
        snprintf(h.model, sizeof h.model, "%s", model_.c_str());
        h.nring = 1;
        h.ring_pos[0] = fwd;
        h.ring_pos[1] = -1;
        if (ck_pos > 0 && ck_pos < fwd && fwd - ck_pos > 0 && ck_ptr_() != nullptr) {
            h.nring = 2;
            h.ring_pos[1] = ck_pos;
        }
        e.toks.assign(tok.begin(), tok.begin() + fwd);
        uint64_t key = 1469598103934665603ull;
        for (int32_t t : e.toks) key = (key ^ (uint32_t)t) * 1099511628211ull;
        char name[64];
        snprintf(name, sizeof name, "%016llx.h4cc", (unsigned long long)key);
        const uint64_t need_bytes = file_bytes(h);

        if (ram_park_on && !ssd_on) {
            if (need_bytes > budget) return false;
            // Re-check live free RAM before allocating a new RAM-parked blob (keep >= 2.0 GiB OS headroom).
            const double free_gb = ram_avail_gb();
            if (free_gb > 0.1 && (double)need_bytes > std::max(0.0, free_gb - 2.0) * 1073741824.0 && total() < need_bytes) {
                return false;
            }
            e.in_ram = true;
            e.path = std::string("ram://") + name;
            const size_t payload_bytes = (size_t)(need_bytes - sizeof(CcHeader) - (uint64_t)fwd * 4);
            e.ram_blob.resize(payload_bytes);
            uint8_t* dst = e.ram_blob.data();
            size_t off = 0;
            for (int l = 0; l < nl_; ++l)
                if (swa(l)) {
                    HCK(hipMemcpy(dst + off, r.kcache[l], ring_b(), hipMemcpyDefault));
                    off += ring_b();
                }
            if (h.nring == 2) {
                std::memcpy(dst + off, ck_ptr_(), ring_set_bytes());
                off += ring_set_bytes();
            }
            for (int l = 0; l < nl_; ++l) {
                if (swa(l)) continue;
                const size_t kvb = (size_t)fwd * row_b(), ivb = (size_t)fwd * IVG_B, plb = (size_t)(fwd / 4 + 1) * POOL_B;
                r.sparse_kv_read_host(l, dst + off, kvb); off += kvb;
                r.sparse_ivg_read_host(l, dst + off, ivb); off += ivb;
                r.sparse_pooled_read_host(l, dst + off, plb); off += plb;
            }
        } else {
            e.in_ram = false;
            e.path = dir + "/" + name;
            const std::string tmp = e.path + ".tmp";
            int fd = open_write(tmp);
            if (fd < 0) {
                fprintf(stderr, "[convcache] cannot write %s: %s\n", tmp.c_str(), strerror(errno));
                return false;
            }
            bool ok = wr(fd, &h, sizeof h) && wr(fd, e.toks.data(), (size_t)fwd * 4);
            for (int l = 0; ok && l < nl_; ++l)
                if (swa(l)) ok = d2f(fd, r.kcache[l], ring_b());
            if (ok && h.nring == 2) ok = wr(fd, ck_ptr_(), ring_set_bytes());
            for (int l = 0; ok && l < nl_; ++l) {
                if (swa(l)) continue;
                if (r.kv_resident_on) {
                    ok = wr(fd, r.sparse_kv_src_ptr(l), (size_t)fwd * row_b()) &&
                         wr(fd, r.sparse_ivg_src_ptr(l), (size_t)fwd * IVG_B) &&
                         wr(fd, r.sparse_pooled_src_ptr(l), (size_t)(fwd / 4 + 1) * POOL_B);
                } else {
                    ok = d2f(fd, r.kcache[l], (size_t)fwd * row_b()) && d2f(fd, r.ivg[l], (size_t)fwd * IVG_B) &&
                         d2f(fd, r.pooled[l], (size_t)(fwd / 4 + 1) * POOL_B);
                }
            }
            ok = close_fd(fd) && ok;
            std::error_code ec;
            if (ok) {
                std::filesystem::remove(e.path, ec);
                ec.clear();
                std::filesystem::rename(tmp, e.path, ec);
                if (ec) ok = false;
            }
            if (!ok) {
                std::filesystem::remove(tmp, ec);
                fprintf(stderr, "[convcache] writing %s failed\n", e.path.c_str());
                return false;
            }
        }
        e.bytes = need_bytes;
        e.used = now_wall();
        std::error_code ec;
        for (size_t i = 0; i < ents_.size();) {
            const CcEntry& o = ents_[i];
            const bool is_protected = (protect_id != 0 && o.id == protect_id);
            if (!is_protected && (o.path == e.path || (o.h.ntok <= fwd && common(o.toks.data(), o.h.ntok, e.toks) == o.h.ntok))) {
                if (!o.in_ram && o.path != e.path) std::filesystem::remove(o.path, ec);
                ents_.erase(ents_.begin() + (long)i);
            } else {
                ++i;
            }
        }
        ents_.push_back(std::move(e));
        evict(protect_id);
        fprintf(stderr, "[convcache] parked %d tokens (%s, %.2f GB, ring sets at %d%s) in %.0f ms\n", fwd, name, ents_.back().bytes / 1e9, h.ring_pos[0],
                h.nring == 2 ? (" and " + std::to_string(h.ring_pos[1])).c_str() : "", (now_s() - t0) * 1000.0);
        return true;
    }

    // Resolve Pick safely by stable entry ID (never trusts a stale vector index after park()/evict()).
    int find_entry(const Pick& p) const {
        if (p.id != 0) {
            for (size_t i = 0; i < ents_.size(); ++i)
                if (ents_[i].id == p.id) return (int)i;
            return -1;
        }
        if (p.ent >= 0 && (size_t)p.ent < ents_.size()) return p.ent;
        return -1;
    }

    bool restore(Runner& r, const Pick& p, std::string& err) {
        const int idx = find_entry(p);
        if (idx < 0) {
            err = "parked entry no longer present";
            return false;
        }
        const CcEntry& e = ents_[(size_t)idx];
        const int s = p.start;
        if (p.set < 0 || p.set >= e.h.nring || s <= 0 || s > e.h.ntok) {
            err = "invalid parked restore range";
            return false;
        }
        const double t0 = now_s();
        if (!r.kv_ensure(s + 16)) {
            err = "context too small for the parked sequence";
            return false;
        }
        HCK(hipDeviceSynchronize());
        const CcHeader& h = e.h;
        if (e.in_ram) {
            const uint8_t* src = e.ram_blob.data();
            size_t rs = (size_t)p.set * ring_set_bytes();
            for (int l = 0; l < nl_; ++l)
                if (swa(l)) {
                    HCK(hipMemcpy(r.kcache[l], src + rs, ring_b(), hipMemcpyDefault));
                    rs += ring_b();
                }
            size_t off = (size_t)h.nring * ring_set_bytes();
            const size_t kvb = (size_t)h.ntok * row_b(), ivb = (size_t)h.ntok * IVG_B, plb = (size_t)(h.ntok / 4 + 1) * POOL_B;
            for (int l = 0; l < nl_; ++l) {
                if (swa(l)) continue;
                r.sparse_kv_write_from_host(l, src + off, s);
                r.sparse_ivg_write_from_host(l, src + off + kvb, s);
                r.sparse_pooled_write_from_host(l, src + off + kvb + ivb, s / 4 + 1);
                off += kvb + ivb + plb;
            }
        } else {
            int fd = open_read(e.path);
            if (fd < 0) {
                err = std::string("cannot open ") + e.path;
                return false;
            }
            uint64_t off = sizeof(CcHeader) + (uint64_t)h.ntok * 4;
            bool ok = true;
            uint64_t rs = off + (uint64_t)p.set * ring_set_bytes();
            for (int l = 0; ok && l < nl_; ++l)
                if (swa(l)) {
                    ok = f2d(fd, rs, r.kcache[l], ring_b());
                    rs += ring_b();
                }
            off += (uint64_t)h.nring * ring_set_bytes();
            const size_t kvb = (size_t)h.ntok * row_b(), ivb = (size_t)h.ntok * IVG_B, plb = (size_t)(h.ntok / 4 + 1) * POOL_B;
            for (int l = 0; ok && l < nl_; ++l) {
                if (swa(l)) continue;
                if (r.kv_resident_on) {
                    ok = rd(fd, off, r.h_kcache_full[l], (size_t)s * row_b()) &&
                         rd(fd, off + kvb, r.h_ivg_full[l], (size_t)s * IVG_B) &&
                         rd(fd, off + kvb + ivb, r.h_pooled_full[l], (size_t)(s / 4 + 1) * POOL_B);
                    if (ok) r.sparse_res_sync_from_host(l, s);
                } else {
                    ok = f2d(fd, off, r.kcache[l], (size_t)s * row_b()) && f2d(fd, off + kvb, r.ivg[l], (size_t)s * IVG_B) &&
                         f2d(fd, off + kvb + ivb, r.pooled[l], (size_t)(s / 4 + 1) * POOL_B);
                }
                off += kvb + ivb + plb;
            }
            close_fd(fd);
            if (!ok) {
                err = std::string("reading ") + e.path + " failed";
                return false;
            }
        }
        touch((size_t)idx);
        ck_pos = -1;
        fprintf(stderr, "[convcache] restored %d of %d parked tokens (%s, ring set at %d) in %.0f ms\n",
                s, h.ntok, e.in_ram ? "RAM" : "SSD", h.ring_pos[p.set], (now_s() - t0) * 1000.0);
        return true;
    }

    int parked() const { return (int)ents_.size(); }

    // Unit-test hooks (host-only metadata simulation for verifying stable-ID eviction safety without needing a full model).
    uint64_t debug_insert_entry(const std::vector<int32_t>& toks, uint64_t bytes, double used_ts, int ring_sz = 2560, int win_sz = 512) {
        if (ring_ == 0) { ring_ = ring_sz; window_ = win_sz; }
        CcEntry e;
        e.id = ++next_id_;
        e.in_ram = true;
        e.path = "ram://test_" + std::to_string(e.id);
        e.h.ntok = (int32_t)toks.size();
        e.h.nring = 1;
        e.h.ring_pos[0] = (int32_t)toks.size();
        e.h.ring_pos[1] = -1;
        e.toks = toks;
        e.bytes = bytes;
        e.used = used_ts;
        ents_.push_back(std::move(e));
        return ents_.back().id;
    }
    void debug_set_budget(uint64_t b) { budget = b; }
    void debug_evict(uint64_t protect_id = 0) { evict(protect_id); }

private:
    static constexpr size_t STG = (size_t)64 << 20;
    uint8_t* stg_ = nullptr;
    uint8_t* ckbuf_ = nullptr;
    std::vector<uint8_t> ckbuf_vec_;
    std::vector<uint8_t> stg_vec_;
    size_t stg_bytes_ = 0;
    std::vector<CcEntry> ents_;
    uint64_t next_id_ = 0;
    std::string model_;
    uint64_t model_bytes_ = 0, swa_mask_ = 0;
    int nl_ = 0, ring_ = 0, window_ = 0, nswa_ = 0;
    bool kv_q8_ = false;

    bool init_geometry_(Runner& r, const std::string& model_path) {
        std::error_code ec;
        model_bytes_ = 0;
        if (!model_path.empty()) {
            const auto msz = std::filesystem::file_size(model_path, ec);
            if (!ec) model_bytes_ = (uint64_t)msz;
        }
        std::string base = model_path;
        size_t sl = base.find_last_of("/\\");
        if (sl != std::string::npos) base = base.substr(sl + 1);
        model_ = base.substr(0, 255);
        nl_ = r.c.n_layers;
        if (nl_ <= 0 || nl_ > 64) return false;
        ring_ = r.ring;
        window_ = r.c.window;
        kv_q8_ = r.kv_q8;
        swa_mask_ = 0;
        nswa_ = 0;
        for (int l = 0; l < nl_; ++l)
            if (r.c.is_swa[l]) {
                swa_mask_ |= 1ull << l;
                ++nswa_;
            }
        return true;
    }
    bool ensure_ckbuf_() {
        if (ckbuf_ || !ckbuf_vec_.empty()) return true;
        const size_t bytes = ring_set_bytes();
        if (bytes == 0) return false;
        if (hipHostMalloc((void**)&ckbuf_, bytes, hipHostMallocDefault) != hipSuccess) {
            (void)hipGetLastError();
            ckbuf_ = nullptr;
            ckbuf_vec_.resize(bytes);
        }
        return ck_ptr_() != nullptr;
    }
    void ensure_staging_(size_t want) {
        if (stg_ || !stg_vec_.empty()) return;
        size_t sz = want;
        while (sz >= (4ull << 20)) {
            if (hipHostMalloc((void**)&stg_, sz, hipHostMallocDefault) == hipSuccess) {
                stg_bytes_ = sz;
                return;
            }
            (void)hipGetLastError();
            stg_ = nullptr;
            sz >>= 1;
        }
        stg_vec_.resize(4ull << 20);
        stg_bytes_ = stg_vec_.size();
    }
    uint8_t* ck_ptr_() { return ckbuf_ ? ckbuf_ : (ckbuf_vec_.empty() ? nullptr : ckbuf_vec_.data()); }
    const uint8_t* ck_ptr_() const { return ckbuf_ ? ckbuf_ : (ckbuf_vec_.empty() ? nullptr : ckbuf_vec_.data()); }
    uint8_t* stg_ptr_() { return stg_ ? stg_ : (stg_vec_.empty() ? nullptr : stg_vec_.data()); }

    static int popcnt64(uint64_t v) {
        int c = 0;
        while (v) { v &= v - 1; ++c; }
        return c;
    }
    bool swa(int l) const { return (swa_mask_ >> l) & 1; }
    size_t row_b() const { return kv_q8_ ? (size_t)MLA_ROW_Q8_BYTES : (size_t)576 * 2; }
    size_t ring_b() const { return (size_t)ring_ * row_b(); }
    size_t ring_set_bytes() const { return (size_t)nswa_ * ring_b(); }
    uint64_t file_bytes(const CcHeader& h) const {
        const size_t rb = h.kv_q8 ? (size_t)MLA_ROW_Q8_BYTES : (size_t)576 * 2;
        const size_t rsb = (size_t)popcnt64(h.swa_mask) * (size_t)h.ring * rb;
        int nsp = h.n_layers - popcnt64(h.swa_mask);
        return sizeof(CcHeader) + (uint64_t)h.ntok * 4 + (uint64_t)h.nring * rsb +
               (uint64_t)nsp * ((uint64_t)h.ntok * (rb + IVG_B) + (uint64_t)(h.ntok / 4 + 1) * POOL_B);
    }
    uint64_t total() const {
        uint64_t t = 0;
        for (const CcEntry& e : ents_) t += e.bytes;
        return t;
    }
    static double now_wall() {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    }
    void touch(size_t i) {
        ents_[i].used = now_wall();
        if (!ents_[i].in_ram) {
            std::error_code ec;
            std::filesystem::last_write_time(ents_[i].path, std::filesystem::file_time_type::clock::now(), ec);
        }
    }
    void evict(uint64_t protect_id = 0) {
        std::error_code ec;
        while (total() > budget && !ents_.empty()) {
            size_t lo = ents_.size();
            for (size_t i = 0; i < ents_.size(); ++i) {
                if (protect_id != 0 && ents_[i].id == protect_id) continue;
                if (lo == ents_.size() || ents_[i].used < ents_[lo].used) lo = i;
            }
            if (lo == ents_.size()) break;  // only the protected entry remains
            fprintf(stderr, "[convcache] dropped %s (%d tokens): over %.1f GiB\n", ents_[lo].path.c_str(), ents_[lo].h.ntok, budget / 1073741824.0);
            if (!ents_[lo].in_ram) std::filesystem::remove(ents_[lo].path, ec);
            ents_.erase(ents_.begin() + (long)lo);
        }
    }
    static int open_write(const std::string& p) {
#ifdef _WIN32
        return ::_open(p.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        return ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
    }
    static int open_read(const std::string& p) {
#ifdef _WIN32
        return ::_open(p.c_str(), _O_RDONLY | _O_BINARY);
#else
        return ::open(p.c_str(), O_RDONLY);
#endif
    }
    static bool close_fd(int fd) {
#ifdef _WIN32
        return ::_close(fd) == 0;
#else
        return ::close(fd) == 0;
#endif
    }
    static bool wr(int fd, const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        while (n > 0) {
#ifdef _WIN32
            unsigned chunk = (unsigned)std::min<size_t>(n, 1u << 30);
            int w = ::_write(fd, b, chunk);
            if (w <= 0) return false;
#else
            ssize_t w = ::write(fd, b, n);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
#endif
            b += w;
            n -= (size_t)w;
        }
        return true;
    }
    static bool rd(int fd, uint64_t off, void* p, size_t n) {
        uint8_t* b = (uint8_t*)p;
#ifdef _WIN32
        if (::_lseeki64(fd, (__int64)off, SEEK_SET) < 0) return false;
        while (n > 0) {
            unsigned chunk = (unsigned)std::min<size_t>(n, 1u << 30);
            int g = ::_read(fd, b, chunk);
            if (g <= 0) return false;
            b += g;
            n -= (size_t)g;
        }
#else
        while (n > 0) {
            ssize_t g = ::pread(fd, b, n, (off_t)off);
            if (g <= 0) {
                if (g < 0 && errno == EINTR) continue;
                return false;
            }
            b += g;
            off += (uint64_t)g;
            n -= (size_t)g;
        }
#endif
        return true;
    }
    bool d2f(int fd, const void* src, size_t n) {
        const uint8_t* s = (const uint8_t*)src;
        uint8_t* buf = stg_ptr_();
        const size_t cap = stg_bytes_ ? stg_bytes_ : STG;
        while (n > 0) {
            size_t k = std::min(n, cap);
            HCK(hipMemcpy(buf, s, k, hipMemcpyDefault));
            if (!wr(fd, buf, k)) return false;
            s += k;
            n -= k;
        }
        return true;
    }
    bool f2d(int fd, uint64_t off, void* dst, size_t n) {
        uint8_t* d = (uint8_t*)dst;
        uint8_t* buf = stg_ptr_();
        const size_t cap = stg_bytes_ ? stg_bytes_ : STG;
        while (n > 0) {
            size_t k = std::min(n, cap);
            if (!rd(fd, off, buf, k)) return false;
            HCK(hipMemcpy(d, buf, k, hipMemcpyDefault));
            d += k;
            off += k;
            n -= k;
        }
        return true;
    }
    void scan() {
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const std::string n = de.path().filename().string();
            if (n.size() < 6) continue;
            if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {
                std::filesystem::remove(de.path(), ec);
                continue;
            }
            if (n.compare(n.size() - 5, 5, ".h4cc") != 0) continue;
            CcEntry e;
            e.id = ++next_id_;
            e.in_ram = false;
            e.path = de.path().string();
            int fd = open_read(e.path);
            if (fd < 0) continue;
            bool ok = rd(fd, 0, &e.h, sizeof e.h);
            const CcHeader& h = e.h;
            ok = ok && memcmp(h.magic, "H4CC0001", 8) == 0 && h.hdr_bytes == sizeof(CcHeader) && h.n_layers == nl_ && h.ring == ring_ && h.window == window_ &&
                 h.swa_mask == swa_mask_ && h.model_bytes == model_bytes_ && h.kv_q8 == (kv_q8_ ? 1 : 0) &&
                 strncmp(h.model, model_.c_str(), sizeof h.model) == 0 && h.ntok > 0 && h.nring >= 1 && h.nring <= 2;
            const auto fsz = std::filesystem::file_size(de.path(), ec);
            ok = ok && !ec && (uint64_t)fsz == file_bytes(h);
            if (ok) {
                e.toks.resize((size_t)h.ntok);
                ok = rd(fd, sizeof(CcHeader), e.toks.data(), (size_t)h.ntok * 4);
                e.bytes = (uint64_t)fsz;
                auto ft = std::filesystem::last_write_time(de.path(), ec);
                e.used = ec ? now_wall() : std::chrono::duration<double>(ft.time_since_epoch()).count();
            }
            close_fd(fd);
            if (ok) {
                ents_.push_back(std::move(e));
            } else {
                fprintf(stderr, "[convcache] ignoring %s (another model, ring or a damaged file)\n", e.path.c_str());
            }
        }
        evict();
    }
};

}  // namespace hy4
