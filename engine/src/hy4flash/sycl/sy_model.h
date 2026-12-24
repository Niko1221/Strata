// sy_model.h - residency of the Hy4-Flash trunk (Section 1) on the Arc GPU, in slabs of < 4 GiB (Level Zero max single allocation on the A750 is 4 GiB).
// Tensors never straddle a slab. S4_K / S8_K weight matrices are repacked to the RP layout (sy_rp.h) on the host while loading; everything else is copied as is.
// The routed experts (Section 4) stay in host memory and are computed on the CPU (hy4s_cpuexp.h).
#pragma once
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hy4_io.h"
#include "hy4_manifest.h"
#include "strata/artifact/strata_reader.hpp"
#include "sy_common.h"
#include "sy_gguf_loader.h"
#include "sy_rp.h"
#include "sy_xe2_esimd.hpp"

namespace hy4s {

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct SyModel {
    hy4::Manifest man;
    strata::artifact::StrataFileReader rd;
    std::string path;
    bool is_gguf = false;
    GgufModelInfo gguf;
    struct Slab { uint8_t* d = nullptr; uint64_t bytes = 0; };
    std::vector<Slab> slabs;
    std::unordered_map<std::string, const uint8_t*> ptr;
    std::unordered_set<std::string> rp;          // .strata tensors stored in RP layout
    std::unordered_set<std::string> xe2_packed;  // GGUF tensors stored in Xe2 16-row XMX DPAS layout
    std::vector<uint8_t> seed;                   // Section 2 (engram hot seed), host (.strata only)
    uint64_t trunk_bytes = 0, dev_bytes_total = 0, host_bytes_total = 0;
    double t_load = 0;
    bool use_rp = true;

    const uint8_t* tw(const std::string& name) const {
        auto it = ptr.find(name);
        if (it == ptr.end()) {
            fprintf(stderr, "missing tensor %s\n", name.c_str());
            exit(2);
        }
        return it->second;
    }
    bool has_tensor(const std::string& name) const { return ptr.count(name) != 0; }
    bool is_rp(const std::string& name) const { return rp.count(name) != 0; }
    bool is_xe2_packed(const std::string& name) const { return xe2_packed.count(name) != 0; }
    const hy4::TInfo& ti(const std::string& name) const { return man.get(name); }

    // embed_tokens (0.37 GB) is touched only 1..8 rows per decode step, so it stays in PINNED HOST memory (zero-copy reads).
    // kv_b_proj (0.34 GB in compact quantized S5_K) lives in VRAM slabs: we no longer expand it to 1.06 GB of persistent fp16 wk_b/wv_b,
    // saving ~0.72 GB VRAM + 0.34 GB host RAM and cutting decode/verify kv_b read bandwidth by 3x! (HY4S_KVB_HOST=1 keeps kv_b_proj in host RAM.)
    static bool host_resident(const hy4::TInfo& t) {
        if (t.name.find("embed_tokens") != std::string::npos) return true;
        static const bool kvb_host = std::getenv("HY4S_KVB_HOST") && std::getenv("HY4S_KVB_HOST")[0] == '1';
        if (kvb_host && t.name.find("kv_b_proj") != std::string::npos) return true;
        return false;
    }

    static bool wants_rp(const hy4::TInfo& t) {
        if (t.shape.size() != 2) return false;
        if (t.name.find("kv_b_proj") != std::string::npos || t.name.find("embed_tokens") != std::string::npos) return false;  // consumed raw (split at init / row gather)
        return rp_supported(t.fmt, (int)t.cols());
    }

    // Load native GGUF (AngelSlim/Hy4.1-flash-GGUF Shard 1) into < 4 GiB VRAM slabs.
    bool load_gguf(const std::string& model_path, std::string& err, size_t slab_mb = 1400) {
        path = model_path;
        is_gguf = true;
        double t0 = now_s();
        try {
            gguf.shard1_path = model_path;
            gguf.shard2_path = discover_gguf_shard2(model_path);
            gguf.gf = std::make_unique<strata::GgufFile>(model_path);
        } catch (const std::exception& e) {
            err = std::string("gguf open failed: ") + e.what();
            return false;
        }
        if (!parse_gguf_hy41_geometry(*gguf.gf, man, gguf, err)) return false;

        const bool use_xe2 = xe2::esimd_enabled();
        const bool keep_emb_host = (dev_caps().global_mem < (20ull << 30));

        struct Item {
            std::string canonical;
            const strata::TensorInfo* gt = nullptr;
            int fmt = 0;
            int rows = 0, cols = 0;
            uint64_t raw_bytes = 0;
            uint64_t dev_bytes = 0;
            bool pack_xe2 = false;
            bool on_host = false;
        };
        std::vector<Item> items;
        uint64_t max_pack = 0;
        for (const auto& t : gguf.gf->tensors()) {
            const std::string cname = map_gguf_trunk_name(t.name);
            if (cname.empty()) continue;
            // Skip blk.42 trunk weights from main VRAM slabs unless explicitly requested (loaded by SyMtp42 on demand)
            if (t.name.rfind("blk.42.", 0) == 0) continue;

            Item it;
            it.canonical = cname;
            it.gt = &t;
            it.fmt = gguf_type_to_fmt(static_cast<int>(t.type));
            it.raw_bytes = gguf_tensor_byte_size(t);
            if (t.shape.size() == 2) {
                it.cols = static_cast<int>(t.shape[0]);
                it.rows = static_cast<int>(t.shape[1]);
            } else if (t.shape.size() == 1) {
                it.rows = static_cast<int>(t.shape[0]);
                it.cols = 1;
            } else if (t.shape.size() == 3) {
                it.cols = static_cast<int>(t.shape[0]);
                it.rows = static_cast<int>(t.shape[1] * t.shape[2]);
            }
            const bool is_emb = (cname == "model.embed_tokens.weight");
            const bool is_kvb = (cname.find("attn_k_b") != std::string::npos || cname.find("attn_v_b") != std::string::npos);
            it.on_host = is_emb && keep_emb_host;
            it.pack_xe2 = !it.on_host && !is_emb && !is_kvb && t.shape.size() == 2 && use_xe2 &&
                          xe2::pack_supported(it.fmt, it.cols);
            const uint64_t db = it.pack_xe2 ? xe2::packed_bytes(it.fmt, it.rows, it.cols) : it.raw_bytes;
            it.dev_bytes = it.on_host ? 0 : ((db + 255ull) & ~255ull);
            max_pack = std::max(max_pack, it.dev_bytes);
            trunk_bytes += it.raw_bytes;

            hy4::TInfo ti_entry;
            ti_entry.name = cname;
            ti_entry.fmt = it.fmt;
            ti_entry.bytes = it.raw_bytes;
            if (t.shape.size() == 2) ti_entry.shape = {static_cast<int64_t>(it.rows), static_cast<int64_t>(it.cols)};
            else if (t.shape.size() == 1) ti_entry.shape = {static_cast<int64_t>(it.rows)};
            else for (auto d : t.shape) ti_entry.shape.push_back(static_cast<int64_t>(d));
            man.T[cname] = ti_entry;
            items.push_back(std::move(it));
        }

        const uint64_t slab_max = static_cast<uint64_t>(slab_mb) << 20;
        std::vector<std::pair<size_t, size_t>> groups;
        size_t i0 = 0;
        uint64_t acc = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            if (acc + items[i].dev_bytes > slab_max && i > i0) {
                groups.push_back({i0, i - 1});
                i0 = i;
                acc = 0;
            }
            acc += items[i].dev_bytes;
        }
        if (!items.empty()) groups.push_back({i0, items.size() - 1});

        uint8_t* pack_buf = max_pack ? halloc<uint8_t>(max_pack + 4096) : nullptr;
        for (const auto& grp : groups) {
            uint64_t sz = 0;
            for (size_t i = grp.first; i <= grp.second; ++i) sz += items[i].dev_bytes;
            Slab s;
            s.bytes = sz;
            s.d = sz ? dalloc<uint8_t>(sz) : nullptr;
            uint64_t pos = 0;
            for (size_t i = grp.first; i <= grp.second; ++i) {
                const auto& it = items[i];
                const uint8_t* src = gguf.gf->tensor_data(*it.gt);
                if (!src) {
                    err = "gguf tensor_data null for " + it.gt->name;
                    if (pack_buf) sycl::free(pack_buf, Q());
                    return false;
                }
                if (it.on_host) {
                    uint8_t* hp = halloc<uint8_t>(it.raw_bytes + 256);
                    std::memcpy(hp, src, it.raw_bytes);
                    ptr[it.canonical] = hp;
                    host_bytes_total += it.raw_bytes;
                    continue;
                }
                if (it.pack_xe2) {
                    const size_t pb = xe2::packed_bytes(it.fmt, it.rows, it.cols);
                    xe2::pack_weights_host(it.fmt, src, pack_buf, it.rows, it.cols);
                    Q().memcpy(s.d + pos, pack_buf, pb).wait();
                    xe2_packed.insert(it.canonical);
                } else {
                    Q().memcpy(s.d + pos, src, it.raw_bytes).wait();
                }
                ptr[it.canonical] = s.d + pos;
                pos += it.dev_bytes;
            }
            if (s.d) slabs.push_back(s);
            dev_bytes_total += sz;
        }
        if (pack_buf) sycl::free(pack_buf, Q());
        t_load = now_s() - t0;
        fprintf(stderr, "[load-gguf] Hy4.1-%s trunk %.2f GiB -> %.2f GiB VRAM (+ %.2f GiB pinned host) in %zu slabs, %zu tensors (%zu Xe2-packed), %.1f s\n",
                gguf.quant_label.c_str(), trunk_bytes / 1073741824.0, dev_bytes_total / 1073741824.0,
                host_bytes_total / 1073741824.0, slabs.size(), items.size(), xe2_packed.size(), t_load);
        return true;
    }

    // slab_mb: target slab size (must stay < 4096 MiB incl. one tensor). Auto-dispatches GGUF vs legacy .strata!
    bool load(const std::string& model_path, std::string& err, size_t slab_mb = 1400) {
        if (is_gguf_file(model_path)) return load_gguf(model_path, err, slab_mb);
        path = model_path;
        is_gguf = false;
        double t0 = now_s();
        if (!rd.open(path, err)) return false;
        hy4::parse_manifest(rd.manifest_json(), man);
        const auto& h = rd.header();
        trunk_bytes = h.sections[1].byte_length;
        const uint64_t sec1 = h.sections[1].file_offset;
        std::vector<const hy4::TInfo*> ts;
        for (auto& kv : man.T) ts.push_back(&kv.second);
        std::sort(ts.begin(), ts.end(), [](const hy4::TInfo* a, const hy4::TInfo* b) { return a->off < b->off; });
        std::vector<char> isrp(ts.size());
        std::vector<uint64_t> dsz(ts.size());
        uint64_t max_raw = 0, max_out = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            isrp[i] = use_rp && wants_rp(*ts[i]);
            const uint64_t db = isrp[i] ? rp_bytes(ts[i]->fmt, (int)ts[i]->rows(), (int)ts[i]->cols()) : ts[i]->bytes;
            dsz[i] = host_resident(*ts[i]) ? 0 : (db + 255) & ~255ull;
            max_raw = std::max<uint64_t>(max_raw, ts[i]->bytes);
            max_out = std::max<uint64_t>(max_out, dsz[i]);
        }
        const uint64_t slab_max = (uint64_t)slab_mb << 20;
        std::vector<std::pair<size_t, size_t>> groups;  // [first, last] tensor index per slab
        size_t i0 = 0;
        uint64_t acc = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            if (acc + dsz[i] > slab_max && i > i0) {
                groups.push_back({i0, i - 1});
                i0 = i;
                acc = 0;
            }
            acc += dsz[i];
        }
        if (!ts.empty()) groups.push_back({i0, ts.size() - 1});
        hy4::AlignedFile af;
        if (!af.open(path, false)) { err = "open failed"; return false; }
        uint8_t* raw = halloc<uint8_t>(max_raw + 4096);
        uint8_t* out = halloc<uint8_t>(max_out + 4096);
        for (auto& g : groups) {
            uint64_t sz = 0;
            for (size_t i = g.first; i <= g.second; ++i) sz += dsz[i];
            Slab s;
            s.bytes = sz;
            s.d = dalloc<uint8_t>(sz);
            uint64_t pos = 0;
            for (size_t i = g.first; i <= g.second; ++i) {
                const hy4::TInfo& t = *ts[i];
                if (host_resident(t)) {
                    uint8_t* hp = halloc<uint8_t>(t.bytes + 256);
                    if (af.read_at(sec1 + t.off, hp, t.bytes) < t.bytes) { err = "short read of trunk tensor " + t.name; return false; }
                    ptr[t.name] = hp;
                    host_bytes_total += t.bytes;
                    continue;
                }
                if (af.read_at(sec1 + t.off, raw, t.bytes) < t.bytes) { err = "short read of trunk tensor " + t.name; return false; }
                if (isrp[i]) {
                    rp_repack_host(t.fmt, raw, out, (int)t.rows(), (int)t.cols());
                    Q().memcpy(s.d + pos, out, rp_bytes(t.fmt, (int)t.rows(), (int)t.cols())).wait();
                    rp.insert(t.name);
                } else {
                    Q().memcpy(s.d + pos, raw, t.bytes).wait();
                }
                ptr[t.name] = s.d + pos;
                pos += dsz[i];
            }
            slabs.push_back(s);
            dev_bytes_total += sz;
        }
        af.close();
        sycl::free(raw, Q());
        sycl::free(out, Q());
        if (!rd.read_section(2, seed, err)) return false;
        t_load = now_s() - t0;
        fprintf(stderr, "[load] trunk %.2f GB file -> %.2f GB device (+ %.2f GB pinned host) in %zu slabs, %zu tensors (%zu repacked), %.1f s\n", trunk_bytes / 1e9, dev_bytes_total / 1e9, host_bytes_total / 1e9, slabs.size(), man.T.size(), rp.size(), t_load);
        return true;
    }
};

}  // namespace hy4s
