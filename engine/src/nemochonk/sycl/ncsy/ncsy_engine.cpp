// ncsy_engine.cpp - see ncsy_engine.hpp
#include "ncsy_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <type_traits>
#include <unordered_set>

#include "../../ncx/ncx_pack.hpp"

namespace ncsy {

namespace sx = sycl::ext::oneapi::experimental;

struct Engine::TrunkGraphs {
    struct Slot {
        bool captured = false;
        std::vector<int> dsa_bi;
        std::vector<sx::command_graph<sx::graph_state::executable>> segs;
        float* end_cur = nullptr;
        float* end_alt = nullptr;
        float* end_stm = nullptr;
    };
    Slot slots[16];  // (n - 1) * 2 + rec_hist for n in [1..8]
};

static int prefer_l0_gpu_selector(const sycl::device& d) {
    if (!d.is_gpu()) return -1;
    if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) return 1000;
    return 100;
}

std::vector<sycl::device> Engine::enumerate_l0_gpus() {
    std::vector<sycl::device> l0, other;
    for (const auto& plat : sycl::platform::get_platforms()) {
        const bool is_l0 = (plat.get_backend() == sycl::backend::ext_oneapi_level_zero);
        for (const auto& d : plat.get_devices()) {
            if (!d.is_gpu()) continue;
            if (is_l0) l0.push_back(d);
            else other.push_back(d);
        }
    }
    return !l0.empty() ? l0 : other;
}

Engine::Engine()
    : q(prefer_l0_gpu_selector, make_qprops()),
      qc(q.get_context(), q.get_device(), make_qprops()),
      tgraphs(std::make_unique<TrunkGraphs>()) {
    trunk_graph_on = std::getenv("NCSY_NO_TRUNK_GRAPH") == nullptr;
}

Engine::Engine(const sycl::device& dev, int dev_idx_, int layer_begin_, int layer_end_)
    : q(sycl::context(dev), dev, make_qprops()),
      dev_idx(dev_idx_),
      layer_begin(layer_begin_),
      layer_end(layer_end_),
      qc(q.get_context(), dev, make_qprops()),
      tgraphs(std::make_unique<TrunkGraphs>()) {
    trunk_graph_on = std::getenv("NCSY_NO_TRUNK_GRAPH") == nullptr;
}

Engine::~Engine() {
    try { q.wait(); qc.wait(); } catch (...) {}
    if (stage_host) { try { sycl::free(stage_host, q); } catch (...) {} stage_host = nullptr; }
    kv_stage.release(q);
    for (auto& ks : kv_stream) ks.release(q);
    kv_stream.clear();
    xe2.free_all(q);
}

static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// S8_K superblocks [fp16 D][4 x u8 group scale][256 x int8] -> int8 [N][K] followed by fp16 group scales [N][K/64] (D * scale / 255)
static void repack_s8k(const uint8_t* src, int N, int K, uint8_t* dst) {
    const int nsb = K >> 8;
    int8_t* wq = reinterpret_cast<int8_t*>(dst);
    uint16_t* sc = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(N) * K);
    const int nth = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int ti = 0; ti < nth; ++ti) {
        th.emplace_back([=]() {
            for (int n = ti; n < N; n += nth) {
                for (int i = 0; i < nsb; ++i) {
                    const uint8_t* bp = src + (static_cast<size_t>(n) * nsb + i) * 262;
                    const float D = rd_half(bp);
                    std::memcpy(wq + static_cast<size_t>(n) * K + static_cast<size_t>(i) * 256, bp + 6, 256);
                    for (int g = 0; g < 4; ++g) {
                        const float eff = D * (div255(bp[2 + g]));
                        sc[static_cast<size_t>(n) * (K >> 6) + i * 4 + g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(eff));
                    }
                }
            }
        });
    }
    for (auto& t : th) t.join();
}

// S4_K superblocks [fp16 D][4 x u8 group scale][128 x packed u4] -> q4 [N][K/2] followed by fp16 half-scales [N][K/64] (0.5 * D * scale / 255)
static void repack_s4k(const uint8_t* src, int N, int K, uint8_t* dst) {
    const int nsb = K >> 8;
    const size_t halfK = static_cast<size_t>(K) >> 1;
    uint8_t* wq = dst;
    uint16_t* sc = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(N) * halfK);
    const int nth = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int ti = 0; ti < nth; ++ti) {
        th.emplace_back([=]() {
            for (int n = ti; n < N; n += nth) {
                for (int i = 0; i < nsb; ++i) {
                    const uint8_t* bp = src + (static_cast<size_t>(n) * nsb + i) * 134;
                    const float D = rd_half(bp);
                    std::memcpy(wq + static_cast<size_t>(n) * halfK + static_cast<size_t>(i) * 128, bp + 6, 128);
                    for (int g = 0; g < 4; ++g) {
                        const float eff_half = 0.5f * D * div255(bp[2 + g]);
                        sc[static_cast<size_t>(n) * (K >> 6) + i * 4 + g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(eff_half));
                    }
                }
            }
        });
    }
    for (auto& t : th) t.join();
}

void Engine::gguf_transpose_expert(int ei, const uint8_t* w1_src, const uint8_t* w2_src, uint8_t* dst) const {
    const int slot = ei / 512;
    const ExpertEntry& e = ents[static_cast<size_t>(ei)];
    const int c1_gpu = layer_w1_code[static_cast<size_t>(slot)];
    const int c2_gpu = layer_w2_code[static_cast<size_t>(slot)];
    const uint32_t w2o = layer_w2_off[static_cast<size_t>(slot)];
    if (is_r4_soa(c1_gpu)) iq_repack_mat_r4_soa16(e.w1_code, w1_src, 4096, 768, dst, 1);
    else iq_transpose_mat_soa16(e.w1_code, w1_src, 4096, 768, dst, 1);
    if (is_r4_soa(c2_gpu)) iq_repack_mat_r4_soa16(e.w2_code, w2_src, 768, 4096, dst + w2o, 1);
    else iq_transpose_mat_soa16(e.w2_code, w2_src, 768, 4096, dst + w2o, 1);
}

void Engine::gguf_split_ptrs(int ei, const uint8_t*& w1_out, const uint8_t*& w2_out) const {
    const ncx::Expert& gx = gpack->experts[static_cast<size_t>(ei)];
    w1_out = gpack->map + gx.off;
    w2_out = gpack->map + gx.w2_file_off;
}

void Engine::gguf_stage_expert_host(int ei, uint8_t* dst) const {
    const ExpertEntry& e = ents[static_cast<size_t>(ei)];
    if (exp_host[static_cast<size_t>(ei)]) {
        if (exp_host_soa) {
            std::memcpy(dst, exp_host[static_cast<size_t>(ei)], layer_gpu_bytes[static_cast<size_t>(ei / 512)]);
        } else {
            gguf_transpose_expert(ei, exp_host[static_cast<size_t>(ei)], exp_host[static_cast<size_t>(ei)] + e.w2_off, dst);
        }
    } else if (exp_page[static_cast<size_t>(ei)]) {
        gguf_transpose_expert(ei, exp_page[static_cast<size_t>(ei)], exp_page[static_cast<size_t>(ei)] + e.w2_off, dst);
    } else {
        const uint8_t *w1 = nullptr, *w2 = nullptr;
        gguf_split_ptrs(ei, w1, w2);
        gguf_transpose_expert(ei, w1, w2, dst);
    }
}

void Engine::load(const Opts& op) {
    o = op;
    dev_idx = op.dev_idx;
    if (op.layer_begin != 0 || op.layer_end >= 0) {
        layer_begin = op.layer_begin;
        layer_end = op.layer_end;
    }
    CH = o.chunk;
    if (!o.vision.empty()) {
        if (o.vision_gpu) std::fprintf(stderr, "[ncsy] --vision-mode gpu is not implemented in ncsy yet; using CPU vision\n");
        ncx::Pack vp;
        std::string verr;
        if (!vp.open(o.vision, verr)) throw std::runtime_error("vision pack: " + verr);
        vis = std::make_unique<ncxv::CpuVision>();
        if (!vis->load(vp, verr)) throw std::runtime_error("vision: " + verr);
        std::fprintf(stderr, "[ncsy] CPU vision loaded from %s (%.0f MiB RAM)\n", o.vision.c_str(),
                     (double)vis->ram_bytes() / (1024.0 * 1024.0));
    }
    // Open pack via ncx::Pack when --idx is not given (supports both .strata v3.1 and GGUF GSQ-RCO!)
    if (o.idx.empty()) {
        auto pk = std::make_unique<ncx::Pack>();
        std::string err;
        if (!pk->open(o.pack, err)) throw std::runtime_error("pack: " + err);
        is_gguf = pk->is_gguf;
        lids = pk->layer_ids;
        moe_lids = pk->moe_ids;
        if (is_gguf) {
            gpack = std::move(pk);
            for (const auto& pt : gpack->tensors) {
                Tensor t;
                t.name = pt.name;
                t.code = code_of(pt.fmt);
                t.rows = pt.shape.size() >= 2 ? static_cast<int>(pt.shape[0]) : 1;
                t.cols = pt.shape.empty() ? 0 : static_cast<int>(pt.shape.back());
                t.off = pt.off;
                t.bytes = pt.bytes;
                t.fwht = false;
                t.host = gpack->ptr(pt);
                tens[t.name] = t;
            }
            ents.resize(gpack->experts.size());
            for (size_t i = 0; i < gpack->experts.size(); ++i) {
                const ncx::Expert& x = gpack->experts[i];
                ExpertEntry e{};
                e.expert_id = static_cast<uint16_t>(i % 512);
                e.w1_code = x.c1;
                e.w2_code = x.c2;
                e.cluster = 0;
                e.flags = 0;
                e.body_off = x.off;
                e.body_bytes = x.bytes;
                e.w2_off = x.w2off;
                ents[i] = e;
            }
            prior.resize(ents.size());
            for (size_t i = 0; i < ents.size(); ++i) prior[i] = gpack->experts[i].p_hit;
            layer_w1_code.resize(moe_lids.size(), 0);
            layer_w2_code.resize(moe_lids.size(), 0);
            layer_w2_off.resize(moe_lids.size(), 0);
            layer_gpu_bytes.resize(moe_lids.size(), 0);
            for (size_t slot = 0; slot < moe_lids.size(); ++slot) {
                const ExpertEntry& e = ents[slot * 512];
                layer_w1_code[slot] = soa_code_for(e.w1_code);
                layer_w2_code[slot] = soa_code_for(e.w2_code);
                layer_w2_off[slot] = e.w2_off;
                layer_gpu_bytes[slot] = e.body_bytes;
            }
        } else {
            if (!mf.open(o.pack)) throw std::runtime_error("cannot open pack " + o.pack);
            if (std::memcmp(mf.p, "STRATA\0\1", 8) != 0) throw std::runtime_error("not a .strata pack");
            for (int i = 0; i < 6; ++i) {
                std::memcpy(&sec[i][0], mf.p + 0x20 + 64 * i, 8);
                std::memcpy(&sec[i][1], mf.p + 0x20 + 64 * i + 8, 8);
            }
            for (auto& pt : pk->tensors) {
                Tensor t;
                t.name = pt.name;
                t.code = code_of(pt.fmt);
                t.rows = pt.shape.size() >= 2 ? static_cast<int>(pt.shape[0]) : 1;
                t.cols = pt.shape.empty() ? 0 : static_cast<int>(pt.shape.back());
                t.off = pt.off - sec[1][0];
                t.bytes = pt.bytes;
                t.fwht = pt.fwht;
                t.host = mf.p + sec[1][0] + t.off;
                tens[t.name] = t;
            }
            prior.resize(pk->experts.size());
            for (size_t i = 0; i < pk->experts.size(); ++i) prior[i] = pk->experts[i].p_hit;
            manifest_text = pk->manifest_text;
            pk->close();
        }
    } else {
        if (!mf.open(o.pack)) throw std::runtime_error("cannot open pack " + o.pack);
        if (std::memcmp(mf.p, "STRATA\0\1", 8) != 0) throw std::runtime_error("not a .strata pack");
        for (int i = 0; i < 6; ++i) {
            std::memcpy(&sec[i][0], mf.p + 0x20 + 64 * i, 8);
            std::memcpy(&sec[i][1], mf.p + 0x20 + 64 * i + 8, 8);
        }
        std::ifstream f(o.idx);
        if (!f) throw std::runtime_error("cannot open idx " + o.idx);
        std::string line;
        while (std::getline(f, line)) {
            if (line.size() < 3) continue;
            std::istringstream ss(line.substr(2));
            if (line[0] == 'L') { int l; ss >> l; lids.push_back(l); }
            else if (line[0] == 'M') { int l; ss >> l; moe_lids.push_back(l); }
            else if (line[0] == 'T') {
                Tensor t;
                std::string fmt;
                int fw;
                ss >> t.name >> fmt >> t.rows >> t.cols >> t.off >> t.bytes >> fw;
                t.code = code_of(fmt);
                t.fwht = fw != 0;
                t.host = mf.p + sec[1][0] + t.off;
                tens[t.name] = t;
            }
        }
    }
    if (!is_gguf) {
        sec4 = mf.p + sec[4][0];
        if (sec[3][1] >= 14336 * 32) {
            ents.resize(14336);
            std::memcpy(ents.data(), mf.p + sec[3][0], 14336 * 32);
        }
        if (prior.size() != ents.size()) {
            prior.assign(ents.size(), 0.f);
            if (sec[2][1] >= ents.size() * 4) std::memcpy(prior.data(), mf.p + sec[2][0], ents.size() * 4);
        }
    }
    // upload the trunk (everything except what the host reads itself) into one device arena
    const double t0 = now_s();
    xe2.init(q, CH, is_gguf);
    // S8_K and S4_K trunk matrices are repacked into C_S8R / C_S4R; GGUF IQ*/Q4_K/Q8_0 trunk matrices into Wave-3 Xe2 tiles or SOA-16 / lossless R4_SOA16
    const bool allow_s8r = !std::getenv("NCSY_NO_S8R");
    const bool allow_s4r = !std::getenv("NCSY_NO_S4R");
    const bool allow_r4_trunk = is_gguf && !std::getenv("NCSY_NO_R4") && !(o.vram_gib > 0.0 && o.vram_gib <= 14.0);
    // Identify shared-input narrow projection groups (GDP split projections & DSA Q/K/V/indexer.wk) eligible for 1-launch gemm2_jobs
    std::unordered_set<std::string> jobs_tensors;
    if (is_gguf && xe2.gemm2_jobs_on) {
        auto collect_group = [&](const std::string& pf, const char* const* names, int cnt) {
            std::unordered_map<int, std::vector<std::string>> by_code;
            for (int i = 0; i < cnt; ++i) {
                const std::string full = pf + names[i];
                auto it = tens.find(full);
                if (it == tens.end()) continue;
                const Tensor& t = it->second;
                if (t.fwht || t.rows <= 0 || (t.cols % 256) != 0 || !is_gguf_iq(t.code)) continue;
                const int jc = xe2_jobs_code_for(t.code);
                if (jc >= 0) by_code[jc].push_back(full);
            }
            for (const auto& kvg : by_code) {
                if (kvg.second.size() >= 2) {
                    for (const auto& nm : kvg.second) jobs_tensors.insert(nm);
                }
            }
        };
        static const char* const kGdpParts[6] = {"wq.weight", "wk.weight", "wv.weight", "wgate.weight", "wdecay.weight", "wbeta.weight"};
        static const char* const kDsaParts[4] = {"wq.weight", "wk.weight", "wv.weight", "indexer.wk.weight"};
        for (int lid : lids) {
            const std::string pf = "layers." + std::to_string(lid) + ".attention.";
            if (is_gdp_layer(lid) && !has(pf + "w_gdp_in.weight")) {
                collect_group(pf, kGdpParts, 6);
            } else if (!is_gdp_layer(lid) && has(pf + "wq.weight")) {
                collect_group(pf, kDsaParts, 4);
            }
        }
    }
    std::unordered_map<std::string, int> wire_codes;
    int n_s4r = 0, n_r4_trunk = 0, n_soa_trunk = 0, n_xe2_trunk = 0, n_xe2_jobs = 0;
    for (auto& kv : tens) {
        Tensor& t = kv.second;
        if (kv.first == "tok_embeddings.weight" || t.rows <= 0 || (t.cols % 256) != 0) continue;
        if (allow_s8r && t.code == C_S8K) {
            t.repack = true;
            t.code = C_S8R;
            t.bytes = mat_bytes(C_S8R, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
        } else if (allow_s4r && t.code == C_S4K) {
            t.repack = true;
            t.code = C_S4R;
            t.bytes = mat_bytes(C_S4R, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
            ++n_s4r;
        } else if (is_gguf && is_gguf_iq(t.code)) {
            const int wc = t.code;
            wire_codes[kv.first] = wc;
            const int j2c = jobs_tensors.count(kv.first) ? xe2_jobs_code_for(wc) : -1;
            const int x2c = (j2c < 0 && xe2.iqx_on) ? xe2_iq_code_for(wc) : -1;
            const int r4c = allow_r4_trunk ? r4_code_for(wc) : -1;
            t.repack = true;
            if (j2c >= 0) {
                t.code = j2c;
                t.bytes = Xe2State::iq_packed_bytes(j2c, t.rows, t.cols);
                ++n_xe2_jobs;
            } else if (x2c >= 0) {
                t.code = x2c;
                t.bytes = Xe2State::iq_packed_bytes(x2c, t.rows, t.cols);
                ++n_xe2_trunk;
            } else if (r4c >= 0) {
                t.code = r4c;
                t.bytes = iq_mat_bytes(r4c, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
                ++n_r4_trunk;
            } else {
                t.code = soa_code_for(wc);
                t.bytes = iq_mat_bytes(t.code, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
                ++n_soa_trunk;
            }
        }
    }
    size_t total = 0;
    for (auto& kv : tens) {
        if (kv.first == "tok_embeddings.weight") continue;  // stays host-resident (~0.8-1.5 GiB VRAM reclaimed for experts!)
        if (kv.second.code != 21 || kv.first == "sq.e8p_tables") total += (kv.second.bytes + 255) & ~size_t(255);
    }
    uint8_t* arena = dalloc<uint8_t>(total);
    trunk_bytes = total;
    size_t cur_off = 0;
    const int nth_repack = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    for (auto& kv : tens) {
        Tensor& t = kv.second;
        if (kv.first == "tok_embeddings.weight") {
            t.dev = nullptr;
            emb_row_bytes = is_gguf_iq(t.code) ? iq_mat_bytes(t.code, 1, static_cast<size_t>(D)) : mat_bytes(t.code, 1, static_cast<size_t>(D));
            continue;
        }
        if (t.code == 21 && kv.first != "sq.e8p_tables") continue;
        t.dev = arena + cur_off;
        cur_off += (t.bytes + 255) & ~size_t(255);
        std::vector<uint8_t> tmp;
        const uint8_t* srcp = t.host;
        if (t.repack) {
            tmp.resize(t.bytes);
            if (t.code == C_S8R) repack_s8k(t.host, t.rows, t.cols, tmp.data());
            else if (t.code == C_S4R) repack_s4k(t.host, t.rows, t.cols, tmp.data());
            else if (is_xe2_iq(t.code)) xe2.iq_pack_weights(t.code, t.host, tmp.data(), t.rows, t.cols, nth_repack);
            else if (is_r4_soa(t.code)) iq_repack_mat_r4_soa16(wire_codes.at(kv.first), t.host, t.rows, t.cols, tmp.data(), nth_repack);
            else if (is_native_soa(t.code)) iq_transpose_mat_soa16(wire_codes.at(kv.first), t.host, t.rows, t.cols, tmp.data(), nth_repack);
            srcp = tmp.data();
        }
        for (uint64_t c = 0; c < t.bytes; c += (256u << 20)) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(256u << 20, t.bytes - c));
            q.memcpy(t.dev + c, srcp + c, n);
        }
        q.wait();
    }
    has_e8p = has("sq.e8p_tables");
    if (has_e8p) {
        e8p = tens.at("sq.e8p_tables").dev;
    } else {
        e8p = dalloc<uint8_t>(2048);
        q.memset(e8p, 0, 2048).wait();
    }
    if (is_gguf) {
        iq_tbl = iq_alloc_tables(q);
        std::fprintf(stderr, "[ncsy] GGUF trunk %.2f GiB uploaded in %.1fs (%zu tensors: %d Xe2-Jobs, %d Xe2-IQ, %d R4_SOA16, %d SOA-16)\n",
                     total / 1073741824.0, now_s() - t0, tens.size(), n_xe2_jobs, n_xe2_trunk, n_r4_trunk, n_soa_trunk);
    } else {
        std::fprintf(stderr, "[ncsy] trunk %.2f GiB uploaded in %.1fs (%zu tensors, %d native S4_K)\n",
                     total / 1073741824.0, now_s() - t0, tens.size(), n_s4r);
    }

    no_xmx = std::getenv("NCSY_NO_XMX") != nullptr;
    i8pf = std::getenv("NCSY_NO_I8PF") == nullptr;

    // Plan DSA KV residency (--kv-resident <cells> & --kv-grow / --no-kv-grow) BEFORE chunk auto-sizing & alloc_state()
    int n_dsa = 0;
    for (int lid : lids) if (has("layers." + std::to_string(lid) + ".attention.wq.weight") && !is_gdp_layer(lid)) ++n_dsa;
    {
        int cli_kv_res = o.kv_resident;
        if (cli_kv_res < 0) {
            if (const char* ev = std::getenv("NCSY_KV_RESIDENT"); ev && ev[0]) cli_kv_res = std::atoi(ev);
        }
        int cli_kv_grow = o.kv_grow;
        if (cli_kv_grow < 0) {
            if (const char* ev = std::getenv("NCSY_KV_GROW"); ev && ev[0]) cli_kv_grow = std::atoi(ev);
        }
        kv_host_dma = kv_env_flag(std::getenv("NCSY_KV_HOST_DMA"), true);
        kv_host_lazy = kv_env_flag(std::getenv("NCSY_KV_HOST_LAZY"), true);
        bool is_uma = false;
        try { is_uma = q.get_device().get_info<sycl::info::device::host_unified_memory>(); } catch (...) {}
        try {
            const std::string dname = q.get_device().get_info<sycl::info::device::name>();
            if (dname.find("Arc(TM) Pro") != std::string::npos || dname.find("B580") != std::string::npos ||
                dname.find("B570") != std::string::npos || dname.find("B70") != std::string::npos ||
                dname.find("B60") != std::string::npos || dname.find("A770") != std::string::npos ||
                dname.find("A750") != std::string::npos || dname.find("A580") != std::string::npos) {
                is_uma = false;
            }
        } catch (...) {}
        const double total_vram_gib = (o.vram_gib > 0.0)
            ? o.vram_gib
            : (static_cast<double>(q.get_device().get_info<sycl::info::device::global_mem_size>()) / 1073741824.0);
        kv_host_pin_cap = kv_host_pin_ceiling_bytes();
        const KvStreamDecision ksd = kv_stream_plan(total_vram_gib, o.max_ctx, n_dsa, is_uma, kv_host_pin_cap,
                                                    cli_kv_res, cli_kv_grow, kv_host_lazy);
        kv_stream_on = ksd.enabled;
        kv_resident_cells = ksd.resident_cells;
        const KvGrowDecision kgd = kv_grow_plan(total_vram_gib, o.max_ctx, n_dsa, kv_stream_on, cli_kv_grow);
        kv_grow_on = kgd.enabled;
        kv_grow_init_cells = kgd.enabled ? kgd.init_cells : o.max_ctx;
        if (kv_stream_on) {
            std::fprintf(stderr, "[ncsy] [kv-resident] ON (%s): ctx=%d -> VRAM window %d cells (%.1f MiB), "
                                 "full host KV %.2f GiB (pin_cap=%.2f GiB, dma=%d, lazy=%d)\n",
                         ksd.reason, o.max_ctx, kv_resident_cells,
                         static_cast<double>(ksd.vram_res_bytes) / 1048576.0,
                         static_cast<double>(ksd.full_host_bytes) / 1073741824.0,
                         static_cast<double>(kv_host_pin_cap) / 1073741824.0,
                         kv_host_dma ? 1 : 0, kv_host_lazy ? 1 : 0);
        } else if (kv_grow_on) {
            std::fprintf(stderr, "[ncsy] [kv-grow] ON (%s): init=%d cells (%.1f MiB) -> max_ctx=%d (%.2f GiB max, chunked USM)\n",
                         kgd.reason, kv_grow_init_cells,
                         static_cast<double>(static_cast<uint64_t>(n_dsa) * static_cast<uint64_t>(kv_grow_init_cells) * kKvLayerRowBytes) / 1048576.0,
                         o.max_ctx,
                         static_cast<double>(static_cast<uint64_t>(n_dsa) * static_cast<uint64_t>(o.max_ctx) * kKvLayerRowBytes) / 1073741824.0);
        } else if (cli_kv_res > 0 || cli_kv_grow > 0) {
            std::fprintf(stderr, "[ncsy] [kv] flat VRAM KV (%s / %s, ctx=%d)\n", ksd.reason, kgd.reason, o.max_ctx);
        }
    }

    // Honest VRAM-aware chunk auto-sizing before state+scratch allocation so 512K fits 12 GB B580 and 1M fits 32 GB B70!
    {
        int owned_dsa = 0;
        for (size_t bi = 0; bi < lids.size(); ++bi) {
            if (!owns_layer_idx(static_cast<int>(bi))) continue;
            const int lid = lids[bi];
            if (has("layers." + std::to_string(lid) + ".attention.wq.weight") && !is_gdp_layer(lid)) ++owned_dsa;
        }
        const int eff_par = std::max(1, std::min(o.parallel, kMaxParallel));
        const int kv_init_cells = kv_stream_on ? kv_resident_cells : (kv_grow_on ? kv_grow_init_cells : o.max_ctx);
        const double kv_gib = static_cast<double>(eff_par) * static_cast<double>(owned_dsa) * static_cast<double>(kv_init_cells) * (256 + 256 + 128) * 2.0 / 1073741824.0;
        const double fg0 = (o.vram_gib > 0) ? std::min(free_gib(), o.vram_gib - tracked_bytes / 1073741824.0) : free_gib();
        const double avail_after_kv = fg0 - kv_gib - o.reserve_gib;
        while (CH > 128 && (0.38 + 0.62 * (CH / 1024.0)) > std::max(0.55, avail_after_kv - 0.25)) {
            CH /= 2;
        }
        if (CH != o.chunk) {
            std::fprintf(stderr, "[ncsy] auto-sized chunk %d -> %d for ctx=%d (init KV %.2f GiB, free after KV %.2f GiB)\n",
                         o.chunk, CH, o.max_ctx, kv_gib, avail_after_kv);
        }
    }

    alloc_state();

    // expert pool
    exp_dev.assign(28 * 512, nullptr);
    size_t maxbody = 0;
    for (auto& e : ents) maxbody = std::max<size_t>(maxbody, e.body_bytes);
    if (is_gguf) {
        // Reserve max possible R4 slab size for scratch/pin so any R4-upgraded or Q8_0 slab fits cleanly
        const size_t r4_slab = ((iq_mat_bytes(C_R4_IQ3S, 4096, 768) + 63u) & ~size_t(63u)) +
                               ((iq_mat_bytes(C_R4_IQ3S, 768, 4096) + 63u) & ~size_t(63u));
        maxbody = std::max(maxbody, r4_slab);
    }
    scratch_bytes = maxbody;
    for (int i = 0; i < kScratch; ++i) scratch[i] = dalloc<uint8_t>(scratch_bytes);
    for (int i = 0; i < kScratch; ++i) pin[i] = halloc<uint8_t>(scratch_bytes);
    const size_t ch_host = static_cast<size_t>(std::max(CH, 4096));
    const size_t tiles_cap_host = 2 * (ch_host * 10 / 8 + 1100);
    tiles_cap = 2 * (static_cast<size_t>(CH) * 10 / 8 + 1100);
    tiles_d = dalloc<Tile>(tiles_cap);
    for (int r = 0; r < kPfring; ++r) {
        tiles_ring_h[r] = halloc<Tile>(tiles_cap_host);
        rows_ring_h[r] = halloc<int32_t>(ch_host * 10);
        pos_ring_h[r] = halloc<int32_t>(ch_host * 10);
        rf1_ring_pf_h[r] = halloc<uint8_t>(ch_host * 10);
        rf2_ring_pf_h[r] = halloc<uint8_t>(ch_host * 10);
    }
    y1 = dalloc<float>(static_cast<size_t>(CH) * 10 * 4096);
    xall = dalloc<float>(static_cast<size_t>(CH) * 10 * 768);
    if (is_gguf) {
        xh = dalloc<sycl::half>(static_cast<size_t>(CH + 64) * 4096);
        const size_t n_qraw = std::max<size_t>(static_cast<size_t>(CH) * 10u, 80u) * (4096u / 32u);
        const size_t n_qt8_dense = ((static_cast<size_t>(CH) + 7u) / 8u) * (12288u / 32u);
        // Shared activation quantization arena: serves Q81Blk (decode/verify) OR dense/bucketed-MoE Q81Tile8 (prefill).
        // Eliminating Q81Tile8Split frees ~24 MiB vs legacy layout while fitting all bucketed prefill MoE tiles!
        const size_t n_qt8_moe = std::max<size_t>(n_qt8_dense, (static_cast<size_t>(CH) * 10u / 8u + 640u) * (4096u / 32u));
        const size_t arena_bytes = std::max(n_qraw * sizeof(Q81Blk), n_qt8_moe * sizeof(Q81Tile8));
        uint8_t* iq_arena = dalloc<uint8_t>(arena_bytes);
        iq_qraw = reinterpret_cast<Q81Blk*>(iq_arena);
        iq_qt8 = reinterpret_cast<Q81Tile8*>(iq_arena);
        iq_qsp8 = nullptr;
        iq_moe_qt8_cap = arena_bytes / sizeof(Q81Tile8);
        if (!o.dmtp5.empty()) {
            xq8 = dalloc<int8_t>(static_cast<size_t>(128 + 64) * 4096);
            sx8 = dalloc<float>(static_cast<size_t>(128 + 64) * (4096 / 64));
        }
    } else {
        if (!i8pf || no_xmx) {
            xh = dalloc<sycl::half>(static_cast<size_t>(CH + 64) * 12288);
            xall_h = dalloc<sycl::half>(static_cast<size_t>(CH) * 10 * 768 + 64 * 768);
            y1_h = dalloc<sycl::half>(static_cast<size_t>(CH) * 10 * 4096 + 64 * 4096);
        } else {
            xh = dalloc<sycl::half>(static_cast<size_t>(CH + 64) * 4096);
        }
        {
            std::vector<uint8_t> tb(4608, 0);
            const uint8_t* e8h = tens.at("sq.e8p_tables").host;
            for (int i = 0; i < 2048; ++i) { tb[i] = e8h[i]; tb[2048 + i] = e8h[i] ? static_cast<uint8_t>(256 - e8h[i]) : 0; }
            auto val2 = [](int n) { static const int v[8] = {0, 1, 2, 3, 4, 6, 8, 12}; const int m = v[n & 7]; return (n & 8) ? -m : m; };
            for (int bt = 0; bt < 256; ++bt) {
                const uint16_t u = static_cast<uint16_t>((val2(bt & 15) & 255) | ((val2(bt >> 4) & 255) << 8));
                tb[4096 + 2 * bt] = static_cast<uint8_t>(u & 255);
                tb[4096 + 2 * bt + 1] = static_cast<uint8_t>(u >> 8);
            }
            i8tab_d = dalloc<uint8_t>(4608);
            q.memcpy(i8tab_d, tb.data(), 4608).wait();
            xq_all = dalloc<int8_t>((static_cast<size_t>(CH) * 10 + 64) * 768);
            sx_all = dalloc<float>((static_cast<size_t>(CH) * 10 + 64) * 12);
            y1q = dalloc<int8_t>((static_cast<size_t>(CH) * 10 + 64) * 4096);
            y1s = dalloc<float>((static_cast<size_t>(CH) * 10 + 64) * 64);
        }
        xq8 = dalloc<int8_t>(static_cast<size_t>(CH + 64) * 12288);
        sx8 = dalloc<float>(static_cast<size_t>(CH + 64) * (12288 / 64));
    }
    rf1_d = dalloc<uint8_t>(static_cast<size_t>(CH) * 10);
    rf2_d = dalloc<uint8_t>(static_cast<size_t>(CH) * 10);
    pool = new Pool(std::max(2u, std::min(16u, std::thread::hardware_concurrency() / 2)));
    items_d = dalloc<MultiItem>(160);
    items_h = halloc<MultiItem>(160);
    bitems_d = dalloc<BatchMultiItem>(160);
    bitems_h = halloc<BatchMultiItem>(160);
    d_nuniq = dalloc<int32_t>(1);
    xin10 = dalloc<float>(80 * 768);
    h10 = dalloc<float>(80 * 4096);
    xsc = dalloc<float>(8 * D);
    idx_h = halloc<int32_t>(ch_host * 10);
    zin_h = halloc<float>(8 * 768);
    for (int r = 0; r < kVring; ++r) {
        items_ring_h[r] = halloc<MultiItem>(20);
        bitems_ring_h[r] = halloc<BatchMultiItem>(160);
        rf1_ring_h[r] = halloc<uint8_t>(80);
        rf2_ring_h[r] = halloc<uint8_t>(80);
        eo_cpu_ring_h[r] = halloc<float>(32 * 768);
    }
    am_h = halloc<int32_t>(16);
    ed_upd_h = halloc<ExpDev>(2 * kPromoPin);
    cpu_moe = new CpuMoePool(has_e8p ? tens.at("sq.e8p_tables").host : nullptr);
    dyn_cache = std::getenv("NCSY_NO_DYN_CACHE") == nullptr;
    if (const char* e = std::getenv("NCSY_ADAPTIVE_CACHE")) adaptive_cache = std::atoi(e) != 0;
    if (const char* e = std::getenv("NCSY_HEAT_HALF")) heat_half = std::max(16.0, std::atof(e));
    if (const char* e = std::getenv("NCSY_PROMO_STEP")) promo_step = std::max(0, std::min(static_cast<int>(kPromoPin), std::atoi(e)));
    if (const char* e = std::getenv("NCSY_PROMO_BULK")) promo_bulk = std::max(0, std::atoi(e));
    if (!o.dmtp5.empty()) {
        bool mtp_ok = false;
        std::string mtp_err;
        try {
            hfin_raw = dalloc<float>(static_cast<size_t>(CH) * D);
            mtp_ok = mtp_load(*this, o.dmtp5);
            if (!mtp_ok) mtp_err = "unsupported or invalid drafter pack";
        } catch (const std::exception& ex) {
            mtp_ok = false;
            mtp_err = ex.what();
        }
        if (!mtp_ok) {
            std::fprintf(stderr, "[ncsy] WARNING: drafter failed to load (%s: %s); continuing without speculative drafting\n",
                         o.dmtp5.c_str(), mtp_err.c_str());
            mtp.loaded = false;
            if (hfin_raw) { sycl::free(hfin_raw, q); hfin_raw = nullptr; }
        }
    } else if (o.alloc_rb) {
        if (mtp_init_rollback(*this)) {
            std::fprintf(stderr, "[ncsy] GPU%d GDP rollback buffers ready (%d tensors, %d slots)\n",
                         dev_idx, mtp.n_rb, MtpState::HIST_SLOTS);
        }
    }
    {
        size_t bad_al = 0;
        for (auto& e : ents) if (e.w2_off % 8) ++bad_al;
        g_multi_lc = bad_al == 0 && !std::getenv("NCSY_OLD_MULTI");
        std::fprintf(stderr, "[ncsy] lane-contiguous expert GEMV: %s (slabs with w2_off %% 8 != 0: %zu)\n", g_multi_lc ? "on" : "off", bad_al);
    }
    if (is_gguf) {
        uniform_flags = !ents.empty();
    } else {
        uniform_flags = !ents.empty();
        for (auto& e : ents) if (e.flags != 3) uniform_flags = false;
    }
    std::fprintf(stderr, "[ncsy] expert flags uniform (%s): %d\n", is_gguf ? "GGUF unrotated" : "FWHT on w1 and w2", uniform_flags ? 1 : 0);
    if (o.parallel > 1) alloc_extra_slots();
    double fg = free_gib();
    double budget = fg > 0 ? fg - o.reserve_gib : 20.0;
    if (o.pool_gib >= 0) budget = std::min(budget, o.pool_gib);
    if (o.vram_gib > 0) budget = std::min(budget, o.vram_gib - tracked_bytes / 1073741824.0);
    {
        // Enforce safe physical VRAM cap during kv_grow_ensure() / restore_trimmed_expert_chunks() even when
        // o.vram_gib == 0 OOTB (on Windows WDDM, aligned_alloc_device silently spills into shared RAM instead of throwing!).
        const double phys_cap_gib = std::max(0.0, tracked_bytes / 1073741824.0 + std::max(0.0, fg - o.reserve_gib));
        const double eff_cap_gib = (o.vram_gib > 0.0) ? std::min(o.vram_gib, phys_cap_gib) : phys_cap_gib;
        vram_cap_bytes = static_cast<size_t>(eff_cap_gib * 1073741824.0);
    }
    std::fprintf(stderr, "[ncsy] VRAM free %.2f GiB after trunk+state+buffers (tracked %.2f GiB, cap %.2f GiB); expert pool budget %.2f GiB\n",
                 fg, tracked_bytes / 1073741824.0, vram_cap_bytes / 1073741824.0, budget);

    // Lossless R4 VRAM-headroom upgrade for whole GGUF MoE layers when 100% of experts fit in VRAM with spare headroom!
    if (is_gguf && !ents.empty() && budget > 0.1 && !std::getenv("NCSY_NO_R4") && !(o.vram_gib > 0.0 && o.vram_gib <= 14.0)) {
        const size_t bud_bytes = static_cast<size_t>(budget * 1073741824.0);
        size_t tot_soa = 0;
        for (size_t i = 0; i < ents.size(); ++i) tot_soa += (static_cast<size_t>(ents[i].body_bytes) + 15u) & ~size_t(15u);
        if (bud_bytes > tot_soa + (128u << 20)) {
            size_t spare = bud_bytes - tot_soa - (128u << 20);
            auto prio = [](int wc) {
                switch (wc) {
                    case C_IQ1_S: return 650; case C_IQ1_M: return 600; case C_IQ2_XXS: return 500; case C_IQ2_XS: return 450;
                    case C_IQ2_S: return 400; case C_IQ3_XXS: return 350; case C_IQ3_S: return 300;
                    default: return 0;
                }
            };
            std::vector<size_t> slots(moe_lids.size());
            std::iota(slots.begin(), slots.end(), 0);
            std::stable_sort(slots.begin(), slots.end(), [&](size_t a, size_t b) {
                const int pa = prio(ents[a * 512].w1_code) + prio(ents[a * 512].w2_code);
                const int pb = prio(ents[b * 512].w1_code) + prio(ents[b * 512].w2_code);
                return pa > pb;
            });
            int n_r4_layers = 0;
            for (size_t sl : slots) {
                const ExpertEntry& e = ents[sl * 512];
                const int r4_1 = r4_code_for(e.w1_code);
                const int r4_2 = r4_code_for(e.w2_code);
                if (r4_1 < 0 && r4_2 < 0) continue;
                const int nc1 = (r4_1 >= 0) ? r4_1 : soa_code_for(e.w1_code);
                const int nc2 = (r4_2 >= 0) ? r4_2 : soa_code_for(e.w2_code);
                const uint32_t b1 = static_cast<uint32_t>(iq_mat_bytes(nc1, 4096, 768));
                const uint32_t b2 = static_cast<uint32_t>(iq_mat_bytes(nc2, 768, 4096));
                const uint32_t nw2o = (b1 + 63u) & ~63u;
                const uint32_t ntot = nw2o + ((b2 + 63u) & ~63u);
                const size_t old_abb = (static_cast<size_t>(e.body_bytes) + 15u) & ~size_t(15u);
                const size_t new_abb = (static_cast<size_t>(ntot) + 15u) & ~size_t(15u);
                const size_t delta = (new_abb > old_abb) ? (new_abb - old_abb) * 512u : 0u;
                if (delta <= spare) {
                    layer_w1_code[sl] = nc1;
                    layer_w2_code[sl] = nc2;
                    layer_w2_off[sl] = nw2o;
                    layer_gpu_bytes[sl] = ntot;
                    spare -= delta;
                    ++n_r4_layers;
                }
            }
            if (n_r4_layers > 0) {
                std::fprintf(stderr, "[ncsy] [R4 headroom] upgraded %d/%zu MoE layers to lossless R4_SOA16 (%.2f GiB spare left)\n",
                             n_r4_layers, moe_lids.size(), spare / 1073741824.0);
            }
        }
    }

    auto gpu_slab_bytes = [&](int i) -> size_t {
        return is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(i / 512)]) : static_cast<size_t>(ents[static_cast<size_t>(i)].body_bytes);
    };

    // Traffic-density ordering (p_hit / slab_bytes): packs maximum hit mass per byte into VRAM, pinned RAM, and pageable RAM.
    // Fallback when all experts carry a uniform (or missing) prior: interleave round-robin across layers so no large-slab layer is starved.
    float p_min = prior.empty() ? 0.f : prior[0];
    float p_max = p_min;
    for (size_t i = 1; i < prior.size(); ++i) {
        if (prior[i] < p_min) p_min = prior[i];
        if (prior[i] > p_max) p_max = prior[i];
    }
    const bool uniform_prior = (p_max <= 0.f) || ((p_max - p_min) <= 1e-7f * std::max(1.0f, p_max));
    auto density_cmp = [&](int a, int b) {
        if (uniform_prior) {
            const int ea = a % 512, eb = b % 512;
            if (ea != eb) return ea < eb;
            return (a / 512) < (b / 512);
        }
        const size_t ba = gpu_slab_bytes(a), bb = gpu_slab_bytes(b);
        const double da = ba ? (static_cast<double>(prior[a]) / static_cast<double>(ba)) : 0.0;
        const double db = bb ? (static_cast<double>(prior[b]) / static_cast<double>(bb)) : 0.0;
        if (da != db) return da > db;
        return prior[a] > prior[b];
    };
    exp_slot_idx.assign(ents.size(), -1);
    exp_miss_cnt.assign(ents.size(), 0);
    exp_in_promo.assign(ents.size(), 0);

    if (!ents.empty() && budget > 0.1) {
        std::vector<int> order(ents.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), density_cmp);
        const size_t bud = static_cast<size_t>(budget * 1073741824.0);

        if (!is_gguf && i8pf && !no_xmx && !std::getenv("NCSY_NO_PP_POOL")) {
            int want_pp = (CH < 4096 && budget >= 14.0) ? 4096 : ((CH < 2048 && budget >= 7.0) ? 2048 : 0);
            if (const char* ep = std::getenv("NCSY_PP_CHUNK")) want_pp = std::atoi(ep);
            if (want_pp > CH) {
                const size_t need = pp_bind_arena(nullptr, want_pp, false);
                if (need + (2ull << 30) <= bud) {
                    try {
                        pp_arena = dalloc<uint8_t>(need);
                        pp_arena_bytes = need;
                        pp_chunk = want_pp;
                        std::fprintf(stderr, "[ncsy] [pp-pool] borrowable tail arena ready: CH_PP=%d (%.2f GiB, decode CH=%d)\n",
                                     pp_chunk, pp_arena_bytes / 1073741824.0, CH);
                    } catch (...) {
                        pp_arena = nullptr;
                        pp_arena_bytes = 0;
                        pp_chunk = 0;
                    }
                }
            }
        }

        const size_t hot_bud = (bud > pp_arena_bytes) ? (bud - pp_arena_bytes) : 0;
        const size_t chunk_sz = 64u << 20;
        uint8_t* cur_chunk = nullptr;
        size_t used = 0, cap = 0, chunk_alloc_bytes = 0;
        size_t pp_used = 0;
        bool in_pp_tail = false;
        std::vector<int> vram_list;
        vram_list.reserve(ents.size());
        for (int i : order) {
            if (layer_end >= 0) {
                const int slot = i / 512;
                bool owned = true;
                if (slot >= 0 && slot < static_cast<int>(moe_lids.size())) {
                    const int mlid = moe_lids[slot];
                    owned = false;
                    for (size_t bi = 0; bi < lids.size(); ++bi) {
                        if (lids[bi] == mlid) { owned = owns_layer_idx(static_cast<int>(bi)); break; }
                    }
                }
                if (!owned) continue;
            }
            const size_t bb = gpu_slab_bytes(i);
            const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
            uint8_t* dst = nullptr;
            if (!in_pp_tail) {
                if (!cur_chunk || used + abb > cap) {
                    // Issue #12329: budget against actual allocated chunk bytes (not sum of packed slabs)
                    // so per-chunk tail slack never overshoots hot_bud / --vram-gib.
                    const size_t rem_bud = (hot_bud > chunk_alloc_bytes) ? (hot_bud - chunk_alloc_bytes) : 0;
                    cur_chunk = nullptr;
                    if (rem_bud >= abb) {
                        size_t req = std::min(chunk_sz, rem_bud);
                        while (req >= abb) {
                            try { cur_chunk = dalloc<uint8_t>(req); cap = req; used = 0; break; } catch (...) {
                                if (req == abb) break;
                                req = std::max(abb, req / 2);
                            }
                        }
                    }
                    if (cur_chunk) {
                        chunk_alloc_bytes += cap;
                        exp_pool_chunks.push_back(ExpPoolChunk{cur_chunk, cap, false, {}});
                    } else {
                        in_pp_tail = true;
                    }
                }
                if (cur_chunk && used + abb <= cap) {
                    dst = cur_chunk + used;
                    used += abb;
                }
            }
            if (!dst && pp_arena && pp_used + abb <= pp_arena_bytes) {
                in_pp_tail = true;
                dst = pp_arena + pp_used;
                pp_used += abb;
            }
            if (!dst) continue;
            exp_dev[i] = dst;
            pool_bytes += abb;
            const uint32_t ck = slab_class(i);
            auto& vec = vram_classes[ck];
            exp_slot_idx[i] = static_cast<int>(vec.size());
            vec.push_back(VramSlot{exp_dev[i], i, 0, 0});
            if (!is_gguf) {
                q.memcpy(exp_dev[i], sec4 + ents[i].body_off, bb);
                ++n_resident;
                if ((n_resident & 255) == 0) q.wait();
            } else {
                vram_list.push_back(i);
                ++n_resident;
            }
        }
        if (is_gguf && !vram_list.empty()) {
            // Parallel 2-bank host transpose into pin[0..63] + overlapped DMA into VRAM!
            const int kHalf = kScratch / 2;
            sycl::event bev[2];
            bool bused[2] = {false, false};
            int b = 0;
            for (size_t i0 = 0; i0 < vram_list.size(); i0 += static_cast<size_t>(kHalf)) {
                const size_t cnt = std::min<size_t>(static_cast<size_t>(kHalf), vram_list.size() - i0);
                if (bused[b]) bev[b].wait();
                pool->run(static_cast<int>(cnt), [&](int k) {
                    const int ei = vram_list[i0 + static_cast<size_t>(k)];
                    const uint8_t *w1 = nullptr, *w2 = nullptr;
                    gguf_split_ptrs(ei, w1, w2);
                    gguf_transpose_expert(ei, w1, w2, pin[b * kHalf + k]);
                });
                for (size_t k = 0; k < cnt; ++k) {
                    const int ei = vram_list[i0 + k];
                    bev[b] = q.memcpy(exp_dev[ei], pin[b * kHalf + static_cast<int>(k)], gpu_slab_bytes(ei));
                }
                bused[b] = true;
                b ^= 1;
            }
        }
        q.wait();
    }
    std::fprintf(stderr, "[ncsy] experts resident %d / %zu (%.2f GiB, %zu size classes, density-seeded), load done %.1fs\n",
                 n_resident, ents.size(), pool_bytes / 1073741824.0, vram_classes.size(), now_s() - t0);

    exp_host.assign(ents.size(), nullptr);
    exp_page.assign(ents.size(), nullptr);
    if (!ents.empty()) {
        double avail_gib = 8.0, total_ram_gib = 16.0;
#ifdef _WIN32
        K32EmptyWorkingSet(GetCurrentProcess());
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        avail_gib = static_cast<double>(ms.ullAvailPhys) / 1073741824.0;
        total_ram_gib = static_cast<double>(ms.ullTotalPhys) / 1073741824.0;
#else
        {
            std::ifstream mi("/proc/meminfo");
            std::string line;
            while (std::getline(mi, line)) {
                std::istringstream iss(line);
                std::string key;
                uint64_t val = 0;
                if (!(iss >> key >> val)) continue;
                if (key == "MemAvailable:") avail_gib = static_cast<double>(val) / (1024.0 * 1024.0);
                else if (key == "MemTotal:") total_ram_gib = static_cast<double>(val) / (1024.0 * 1024.0);
            }
            // Issue #12329: respect Linux cgroup v1/v2 container memory limits (LXC/Docker) in expert host RAM budgeting.
            auto read_u64 = [](const char* path, uint64_t& out) -> bool {
                std::ifstream f(path);
                std::string s;
                if (!(f >> s) || s == "max") return false;
                char* end = nullptr;
                unsigned long long v = std::strtoull(s.c_str(), &end, 10);
                if (!end || *end != '\0') return false;
                out = static_cast<uint64_t>(v);
                return true;
            };
            uint64_t lim = 0, cur = 0;
            const bool cg_v2 = read_u64("/sys/fs/cgroup/memory.max", lim) && read_u64("/sys/fs/cgroup/memory.current", cur);
            const bool cg_v1 = !cg_v2 && read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim) &&
                               read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", cur);
            if ((cg_v2 || cg_v1) && lim > 0 && lim < (1ull << 60)) {
                uint64_t reclaimable = 0;
                std::ifstream st(cg_v2 ? "/sys/fs/cgroup/memory.stat" : "/sys/fs/cgroup/memory/memory.stat");
                std::string k;
                uint64_t v = 0;
                while (st >> k >> v) {
                    if (cg_v2) {
                        if (k == "inactive_file" || k == "file") reclaimable = std::max(reclaimable, v);
                    } else {
                        if (k == "total_cache" || k == "cache" || k == "total_inactive_file" || k == "inactive_file") {
                            reclaimable = std::max(reclaimable, v);
                        }
                    }
                }
                const uint64_t eff_used = cur > reclaimable ? (cur - reclaimable) : 0;
                const double cg_avail_gib = static_cast<double>(lim > eff_used ? (lim - eff_used) : 0) / 1073741824.0;
                const double cg_tot_gib = static_cast<double>(lim) / 1073741824.0;
                if (cg_avail_gib < avail_gib) avail_gib = cg_avail_gib;
                if (cg_tot_gib < total_ram_gib) total_ram_gib = cg_tot_gib;
            }
        }
#endif
        std::fprintf(stderr, "[ncsy] host RAM available %.2f GiB of %.2f GiB\n", avail_gib, total_ram_gib);
        // Reserve headroom for lazy host-pinned DSA KV (--kv-resident) so expert pinning never starves long-ctx KV growth
        const double lazy_kv_reserve_gib = (kv_stream_on && kv_host_lazy)
            ? std::min(static_cast<double>(kv_stream.size()) * static_cast<double>(o.max_ctx) * static_cast<double>(kKvLayerRowBytes) / 1073741824.0,
                       static_cast<double>(kv_host_pin_cap) / 1073741824.0 * 0.5)
            : 0.0;
        const double eff_avail_gib = std::max(0.0, avail_gib - lazy_kv_reserve_gib);
        const double os_headroom = (total_ram_gib <= 36.0) ? 4.2 : 6.0;
        double pinned_budget = o.ram_gib;
        double page_budget = 0.0;
        if (pinned_budget < 0) {
            const double total_host_budget = std::max(0.0, eff_avail_gib - os_headroom);
            pinned_budget = std::max(0.0, std::min(total_host_budget, eff_avail_gib - 5.5));
            page_budget = std::max(0.0, total_host_budget - pinned_budget);
        } else {
            const double total_host_budget = std::max(0.0, eff_avail_gib - os_headroom);
            page_budget = std::max(0.0, total_host_budget - pinned_budget);
        }
        if (std::getenv("NCSY_NO_PAGEABLE")) page_budget = 0.0;
        std::fprintf(stderr, "[ncsy] host expert tier budgets: pinned %.2f GiB, pageable %.2f GiB (OS headroom %.1f GiB)\n",
                     pinned_budget, page_budget, os_headroom);

        std::vector<int> order;
        for (size_t i = 0; i < ents.size(); ++i) if (!exp_dev[i]) order.push_back(static_cast<int>(i));
        std::stable_sort(order.begin(), order.end(), density_cmp);

        std::atomic<int> read_fail{-1};
        auto fill_host_slab = [&](uint8_t* dst, int ei) {
            if (is_gguf) {
                if (!gpack->pread_expert(gpack->experts[static_cast<size_t>(ei)], dst)) {
                    int expected = -1;
                    read_fail.compare_exchange_strong(expected, ei);
                }
            } else {
                std::memcpy(dst, sec4 + ents[static_cast<size_t>(ei)].body_off, ents[static_cast<size_t>(ei)].body_bytes);
            }
        };
        auto check_read_fail = [&](const char* tier_name) {
            const int failed_ei = read_fail.load();
            if (failed_ei >= 0) {
                throw std::runtime_error(std::string("failed to read expert ") + std::to_string(failed_ei) +
                                         " into " + tier_name + " RAM from model file");
            }
        };

        size_t ord_pos = 0;
        if (pinned_budget > 0.1) {
            const size_t bud = static_cast<size_t>(pinned_budget * 1073741824.0);
            const size_t chunk_sz = 64u << 20;
            uint8_t* cur = nullptr;
            size_t used = 0, cap = 0;
            std::vector<std::pair<uint8_t*, int>> todo;
            for (; ord_pos < order.size(); ++ord_pos) {
                const int i = order[ord_pos];
                if (layer_end >= 0) {
                    const int slot = i / 512;
                    bool owned = true;
                    if (slot >= 0 && slot < static_cast<int>(moe_lids.size())) {
                        const int mlid = moe_lids[slot];
                        owned = false;
                        for (size_t bi = 0; bi < lids.size(); ++bi) {
                            if (lids[bi] == mlid) { owned = owns_layer_idx(static_cast<int>(bi)); break; }
                        }
                    }
                    if (!owned) continue;
                }
                const size_t bb = std::max<size_t>(ents[i].body_bytes, gpu_slab_bytes(i));
                const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
                if (ram_bytes + abb > bud) break;
                if (!cur || used + abb > cap) {
                    const size_t rem_bud = (bud > ram_bytes) ? (bud - ram_bytes) : 0;
                    cap = std::max(abb, std::min(chunk_sz, rem_bud));
                    cur = static_cast<uint8_t*>(sycl::malloc_host(cap, q));
                    if (!cur) break;
                    used = 0;
                }
                exp_host[i] = cur + used;
                used += abb;
                ram_bytes += abb;
                todo.push_back({exp_host[i], i});
            }
            pool->run(static_cast<int>(todo.size()), [&](int k) {
                fill_host_slab(todo[k].first, todo[k].second);
            });
            check_read_fail("pinned");
            n_ram = static_cast<int>(todo.size());
        }
        if (page_budget > 0.1 && ord_pos < order.size()) {
            const size_t bud = static_cast<size_t>(page_budget * 1073741824.0);
            const size_t chunk_sz = 64u << 20;
            uint8_t* cur = nullptr;
            size_t used = 0, cap = 0;
            std::vector<std::pair<uint8_t*, int>> todo;
            for (; ord_pos < order.size(); ++ord_pos) {
                const int i = order[ord_pos];
                const size_t bb = std::max<size_t>(ents[i].body_bytes, gpu_slab_bytes(i));
                const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
                if (page_bytes + abb > bud) continue;
                if (!cur || used + abb > cap) {
                    const size_t rem_bud = (bud > page_bytes) ? (bud - page_bytes) : 0;
                    cap = std::max(abb, std::min(chunk_sz, rem_bud));
                    cur = static_cast<uint8_t*>(std::malloc(cap + 64));
                    if (!cur) break;
                    page_chunks.push_back(cur);
                    const uintptr_t al = (reinterpret_cast<uintptr_t>(cur) + 63u) & ~uintptr_t(63u);
                    cur = reinterpret_cast<uint8_t*>(al);
                    used = 0;
                }
                exp_page[i] = cur + used;
                used += abb;
                page_bytes += abb;
                todo.push_back({exp_page[i], i});
            }
            pool->run(static_cast<int>(todo.size()), [&](int k) {
                fill_host_slab(todo[k].first, todo[k].second);
            });
            check_read_fail("pageable");
            n_page = static_cast<int>(todo.size());
        }
        const bool shadow_all = is_gguf && adaptive_cache && dyn_cache && n_resident < static_cast<int>(ents.size());
        if ((pp_arena && pp_arena_bytes > 0) || shadow_all) {
            const uint8_t* lo = pp_arena;
            const uint8_t* hi = pp_arena + pp_arena_bytes;
            std::vector<int> tail_exps;
            for (size_t i = 0; i < ents.size(); ++i) {
                if (exp_dev[i] >= lo && exp_dev[i] < hi && !exp_host[i] && !exp_page[i]) tail_exps.push_back(static_cast<int>(i));
            }
            const size_t n_tail = tail_exps.size();
            if (shadow_all) {
                // GGUF: the adaptive cache may only evict experts that keep a RAM copy, so back the rest of VRAM too, coldest
                // first, as far as the pinned budget goes.
                std::vector<int> rest;
                for (size_t i = 0; i < ents.size(); ++i)
                    if (exp_dev[i] && !(exp_dev[i] >= lo && exp_dev[i] < hi) && !exp_host[i] && !exp_page[i]) rest.push_back(static_cast<int>(i));
                std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) { return density_cmp(b, a); });
                tail_exps.insert(tail_exps.end(), rest.begin(), rest.end());
            }
            const size_t pin_bud = (pinned_budget > 0.1) ? static_cast<size_t>(pinned_budget * 1073741824.0) : 0;
            const size_t pg_bud = (page_budget > 0.1) ? static_cast<size_t>(page_budget * 1073741824.0) : 0;
            size_t tpos = 0, sh_pin_bytes = 0, sh_pg_bytes = 0;
            int sh_pin = 0, sh_pg = 0;
            if (pin_bud > ram_bytes && !tail_exps.empty()) {
                const size_t chunk_sz = 64u << 20;
                uint8_t* cur = nullptr;
                size_t used = 0, cap = 0;
                std::vector<std::pair<uint8_t*, int>> todo;
                for (; tpos < tail_exps.size(); ++tpos) {
                    const int i = tail_exps[tpos];
                    const size_t bb = std::max<size_t>(ents[i].body_bytes, gpu_slab_bytes(i));
                    const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
                    if (ram_bytes + abb > pin_bud) break;
                    if (!cur || used + abb > cap) {
                        const size_t rem_bud = (pin_bud > ram_bytes) ? (pin_bud - ram_bytes) : 0;
                        cap = std::max(abb, std::min(chunk_sz, rem_bud));
                        cur = static_cast<uint8_t*>(sycl::malloc_host(cap, q));
                        if (!cur) break;
                        used = 0;
                    }
                    exp_host[i] = cur + used;
                    used += abb;
                    ram_bytes += abb;
                    sh_pin_bytes += abb;
                    todo.push_back({exp_host[i], i});
                }
                pool->run(static_cast<int>(todo.size()), [&](int k) {
                    fill_host_slab(todo[k].first, todo[k].second);
                });
                check_read_fail("pinned shadow");
                sh_pin = static_cast<int>(todo.size());
            }
            if (pg_bud > page_bytes && tpos < n_tail) {
                const size_t chunk_sz = 64u << 20;
                uint8_t* cur = nullptr;
                size_t used = 0, cap = 0;
                std::vector<std::pair<uint8_t*, int>> todo;
                for (; tpos < n_tail; ++tpos) {
                    const int i = tail_exps[tpos];
                    const size_t bb = std::max<size_t>(ents[i].body_bytes, gpu_slab_bytes(i));
                    const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
                    if (page_bytes + abb > pg_bud) break;
                    if (!cur || used + abb > cap) {
                        const size_t rem_bud = (pg_bud > page_bytes) ? (pg_bud - page_bytes) : 0;
                        cap = std::max(abb, std::min(chunk_sz, rem_bud));
                        cur = static_cast<uint8_t*>(std::malloc(cap + 64));
                        if (!cur) break;
                        page_chunks.push_back(cur);
                        const uintptr_t al = (reinterpret_cast<uintptr_t>(cur) + 63u) & ~uintptr_t(63u);
                        cur = reinterpret_cast<uint8_t*>(al);
                        used = 0;
                    }
                    exp_page[i] = cur + used;
                    used += abb;
                    page_bytes += abb;
                    sh_pg_bytes += abb;
                    todo.push_back({exp_page[i], i});
                }
                pool->run(static_cast<int>(todo.size()), [&](int k) {
                    fill_host_slab(todo[k].first, todo[k].second);
                });
                check_read_fail("pageable shadow");
                sh_pg = static_cast<int>(todo.size());
            }
            if (!tail_exps.empty()) {
                std::fprintf(stderr, "[ncsy] [pp-pool] shadow-backed %d/%zu resident experts (%.2f GiB pinned, %.2f GiB pageable)\n",
                             sh_pin + sh_pg, tail_exps.size(), sh_pin_bytes / 1073741824.0, sh_pg_bytes / 1073741824.0);
            }
        }
    }
    heat_init();
    const int n_file = static_cast<int>(ents.size()) - n_resident - n_ram - n_page;
#if !defined(_WIN32)
    // Issue #12329: drop clean mmap page cache after VRAM + RAM expert tiers are populated so containers do not OOM.
    if (mf.p && mf.size > 0 && n_file == 0) {
        (void)madvise(const_cast<uint8_t*>(mf.p), static_cast<size_t>(mf.size), MADV_DONTNEED);
    }
#endif
    std::fprintf(stderr, "[ncsy] 4-tier experts: VRAM %d (%.2f GiB) | pinned RAM %d (%.2f GiB) | pageable RAM %d (%.2f GiB) | file %d | total load %.1fs\n",
                 n_resident, pool_bytes / 1073741824.0, n_ram, ram_bytes / 1073741824.0, n_page, page_bytes / 1073741824.0, n_file, now_s() - t0);
    if (is_gguf) {
        int vc[16] = {}, hc[16] = {};
        for (size_t i = 0; i < ents.size(); ++i) {
            const int c = ents[i].w1_code - C_IQ1_S;
            if (c >= 0 && c < 16) { if (exp_dev[i]) ++vc[c]; else ++hc[c]; }
        }
        std::fprintf(stderr, "[ncsy] GGUF expert w1 VRAM{iq1s=%d iq1m=%d iq2xxs=%d iq2xs=%d iq2s=%d iq3xxs=%d iq3s=%d iq4xs=%d q4k=%d q8=%d} host{iq1s=%d iq1m=%d iq2xxs=%d iq2xs=%d iq2s=%d iq3xxs=%d iq3s=%d iq4xs=%d q4k=%d q8=%d}\n",
                     vc[0], vc[1], vc[2], vc[3], vc[4], vc[5], vc[6], vc[7], vc[8], vc[9],
                     hc[0], hc[1], hc[2], hc[3], hc[4], hc[5], hc[6], hc[7], hc[8], hc[9]);
    } else {
        int vc[16] = {}, hc[16] = {};
        for (size_t i = 0; i < ents.size(); ++i) {
            const int c = ents[i].w1_code;
            if (c >= 0 && c < 16) {
                if (exp_dev[i]) ++vc[c];
                else ++hc[c];
            }
        }
        std::fprintf(stderr, "[ncsy] expert w1 codecs VRAM{s2=%d s3=%d s4=%d s5=%d s6=%d e8p=%d mx4=%d} host{s2=%d s3=%d s4=%d s5=%d s6=%d e8p=%d mx4=%d}\n",
                     vc[C_S2K], vc[C_S3K], vc[C_S4K], vc[C_S5K], vc[C_S6K], vc[C_E8P], vc[C_MXFP4],
                     hc[C_S2K], hc[C_S3K], hc[C_S4K], hc[C_S5K], hc[C_S6K], hc[C_E8P], hc[C_MXFP4]);
    }

#ifdef _WIN32
    const int default_stage_pinned = 0;
#else
    const int default_stage_pinned = 1;
#endif
    const char* env_stage_pinned = std::getenv("NCSY_STAGE_PINNED");
    const char* env_cpu_moe = std::getenv("NCSY_CPU_MOE");
    const bool all_in_vram = !ents.empty() && (n_resident == static_cast<int>(ents.size()));
    // Issue #11668: on tight-VRAM Intel Arc cards (e.g., 12 GB Arc B580 where <45% of experts fit in VRAM and the rest
    // sit in pinned host RAM), streaming misses directly over PCIe in no-sync GPU mode stalls decode (~7 tok/s);
    // auto-enabling CPU MoE + pinned staging lifts B580 3x (~21 tok/s) while keeping 32 GB Arc Pro B70 untouched.
    const bool low_vram_host_spill = !ents.empty() && !all_in_vram &&
                                     (static_cast<size_t>(n_resident) * 100u < ents.size() * 45u) &&
                                     !std::getenv("NCSY_FORCE_ASYNC");
    const int stage_pinned = env_stage_pinned ? std::atoi(env_stage_pinned)
                                              : (low_vram_host_spill && (!env_cpu_moe || std::atoi(env_cpu_moe) != 0) ? 1 : default_stage_pinned);
    // On Linux, safely enable async_ok + graph replay when 100% of experts fit in VRAM (zero pinned-host PCIe reads);
    // keep safe stage_pinned=1 default for mixed VRAM+pinned on Linux unless NCSY_FORCE_ASYNC is explicitly set.
    async_ok = uniform_flags && !ents.empty() && !std::getenv("NCSY_NO_ASYNC") &&
               (!stage_pinned || (all_in_vram && !env_stage_pinned) || std::getenv("NCSY_FORCE_ASYNC") != nullptr);
    for (size_t i = 0; async_ok && i < ents.size(); ++i) if (!exp_dev[i] && !exp_host[i]) async_ok = false;
    if (env_cpu_moe) {
        cpu_moe_on = std::atoi(env_cpu_moe) != 0;
        if (cpu_moe_on) async_ok = false;
    } else {
        cpu_moe_on = !async_ok || low_vram_host_spill;
        if (cpu_moe_on) async_ok = false;
    }
    if (is_gguf && async_ok) {
        // Pre-transpose Tier-1 pinned slabs to their active GPU layout (SOA-16 or R4_SOA16) in-place!
        std::vector<int> pin_ids;
        for (size_t i = 0; i < ents.size(); ++i) if (exp_host[i]) pin_ids.push_back(static_cast<int>(i));
        if (!pin_ids.empty()) {
            pool->run(static_cast<int>(pin_ids.size()), [&](int k) {
                const int ei = pin_ids[static_cast<size_t>(k)];
                const ExpertEntry& e = ents[static_cast<size_t>(ei)];
                const size_t gbb = gpu_slab_bytes(ei);
                std::vector<uint8_t> tmp(gbb);
                gguf_transpose_expert(ei, exp_host[static_cast<size_t>(ei)], exp_host[static_cast<size_t>(ei)] + e.w2_off, tmp.data());
                std::memcpy(exp_host[static_cast<size_t>(ei)], tmp.data(), gbb);
            });
        }
        exp_host_soa = true;
    }
    // Only immutable device slots can change layout. In particular,
    // CPU workers, the promotion clock and the borrowed arena all read
    // the ordinary pack layout. Do not change any of their inputs.
    bool bmg = false;
    try {
        const auto arch = q.get_device().get_info<sycl::ext::oneapi::experimental::info::device::architecture>();
        bmg = arch == sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g21 ||
              arch == sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g31;
    } catch (...) {
        const std::string dn = q.get_device().get_info<sycl::info::device::name>();
        bmg = dn.find("B70") != std::string::npos || dn.find("B60") != std::string::npos ||
              dn.find("B580") != std::string::npos || dn.find("B570") != std::string::npos ||
              dn.find("Battlemage") != std::string::npos;
    }
    pinned_grid = bmg && i8pf && !no_xmx && uniform_flags && g_multi_lc && !ents.empty() &&
                  !std::getenv("NCSY_SIMPLE_MOE") && !std::getenv("NCSY_LCR1") && !std::getenv("NCSY_LCR2") &&
                  !std::getenv("NCSY_FAKE_STAGE") && !std::getenv("NCSY_ABL") && !n_file && !n_page;
    if (pinned_grid) {
        auto supported = [](int code) { return code == C_E8P || code == C_S3K || code == C_MXFP4; };
        for (size_t i = 0; i < ents.size(); ++i) {
            const auto& e = ents[i];
            if (!supported(e.w1_code) || !supported(e.w2_code) ||
                (!exp_dev[i] && !exp_host[i]) || ((e.w2_off | e.body_bytes) & 15u) ||
                e.w2_off < mat_bytes(e.w1_code, 4096, 768) || e.w2_off > e.body_bytes ||
                e.body_bytes - e.w2_off < mat_bytes(e.w2_code, 768, 4096)) {
                pinned_grid = false;
                break;
            }
        }
    }
    if (pinned_grid) {
        unsigned count = 0;
        auto pack = [&](uint8_t* weight, uint8_t& tag, int k) {
            if (tag == C_MXFP4) return;
            const int code = tag;
            auto* from = scratch[0];
            q.memcpy(from, weight, ExpertRows4::blocks * sb_bytes(code));
            q.parallel_for(sycl::range<1>(ExpertRows4::groups * 16), [=](sycl::id<1> i) {
                ExpertRows4::pack(from, weight, k, code, i[0] / 16, i[0] % 16);
            });
            tag = code == C_E8P ? C_E8P4 : C_S3K4;
            ++count;
        };
        for (const auto& cls : vram_classes) {
            const auto& slots = cls.second;
            for (size_t j = 0; j < fixed_slots(slots.size()); ++j) {
                const auto& slot = slots[j];
                if (pp_arena && slot.ptr >= pp_arena && slot.ptr < pp_arena + pp_arena_bytes) continue;
                auto& e = ents[slot.owner];
                pack(slot.ptr, e.w1_code, 768);
                pack(slot.ptr + e.w2_off, e.w2_code, 4096);
            }
        }
        q.wait_and_throw();
        stage_list = dalloc<StageCopy>(kScratch);
        stage_host = sycl::malloc_host<StageCopy>(kScratch, q);
        std::fprintf(stderr, "[ncsy] BMG four-channel resident matrices: %u, pinned grid: %s\n",
                     count, stage_host ? "enabled" : "off");
    }
    if (async_ok) {
        std::vector<ExpDev> h(ents.size());
        for (size_t i = 0; i < ents.size(); ++i) {
            const ExpertEntry& e = ents[i];
            const size_t sl = i / 512;
            ExpDev d{};
            d.ptr = exp_dev[i] ? exp_dev[i] : exp_host[i];
            static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
            if ((abl & 8) && !exp_dev[i]) d.ptr = scratch[0];
            d.w2_off = is_gguf ? layer_w2_off[sl] : e.w2_off;
            d.w1_code = static_cast<uint8_t>(is_gguf ? layer_w1_code[sl] : e.w1_code);
            d.w2_code = static_cast<uint8_t>(is_gguf ? layer_w2_code[sl] : e.w2_code);
            d.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
            d.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
            d.vram = exp_dev[i] ? 1 : 0;
            h[i] = d;
        }
        ed_d = dalloc<ExpDev>(h.size());
        q.memcpy(ed_d, h.data(), h.size() * sizeof(ExpDev)).wait();
        f1_d = dalloc<uint8_t>(128);
        f2_d = dalloc<uint8_t>(128);
        cnt_d = dalloc<unsigned long long>(2);
        q.memset(cnt_d, 0, 16).wait();
    }
    std::fprintf(stderr, "[ncsy] decode MoE: %s | CPU pool: %d threads (%s) | dynamic VRAM cache: %s\n",
                 async_ok ? "no-sync VRAM+pinned"
                          : (cpu_moe_on ? (stage_pinned ? "early-route + qc DMA pinned-stage + AVX2 T=1" : "early-route + concurrent CPU miss overlap")
                                        : "staged GPU copy"),
                 cpu_moe->nthreads, cpu_moe->use_avx2 ? "AVX2+FMA+F16C" : "scalar", dyn_cache ? "on" : "off");
}

void Engine::alloc_state() {
    int gi = 0, di = 0;
    for (size_t bi = 0; bi < lids.size(); ++bi) {
        if (!owns_layer_idx(static_cast<int>(bi))) continue;
        const int lid = lids[bi];
        const std::string pf = "layers." + std::to_string(lid) + ".";
        if (is_gdp_layer(lid)) gdp_idx[lid] = gi++;
        else if (has(pf + "attention.wq.weight")) dsa_idx[lid] = di++;
    }
    for (int i = 0; i < gi; ++i) {
        gdp_S.push_back(dalloc<float>(24 * 64 * 128));
        gdp_prev.push_back(dalloc<float>(3 * 16896));
    }
    kv_stream.clear();
    kv_stream_host_bytes = 0;
    kv_stream_vram_bytes = 0;
    kv_vram_bytes = 0;
    kv_cap_cells = 0;
    kv_k_cap.clear();
    kv_v_cap.clear();
    kv_ik_cap.clear();
    if (kv_stream_on && di > 0) {
        kv_stream.resize(static_cast<size_t>(di));
        bool ok = true;
        for (int i = 0; i < di; ++i) {
            if (!kv_stream[static_cast<size_t>(i)].init_vram(q, o.max_ctx, kv_resident_cells, &kv_stream_vram_bytes)) {
                ok = false;
                break;
            }
            if (!kv_host_lazy) {
                if (!kv_stream[static_cast<size_t>(i)].ensure_host(q, o.max_ctx, 0, &kv_stream_host_bytes)) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            if (kv_host_dma) {
                const int stg_rows = std::max(CH, 2048);
                if (!kv_stage.init(q, stg_rows, &kv_stream_vram_bytes)) {
                    std::fprintf(stderr, "[ncsy] [kv-resident] stage alloc failed (%d rows); falling back to direct host stores\n", stg_rows);
                    kv_host_dma = false;
                }
            }
            tracked_bytes += kv_stream_vram_bytes;
            kv_cap_cells = o.max_ctx;
        } else {
            std::fprintf(stderr, "[ncsy] [kv-resident] host/VRAM init failed; gracefully falling back to VRAM KV\n");
            kv_stage.release(q);
            for (auto& ks : kv_stream) ks.release(q);
            kv_stream.clear();
            kv_stream_on = false;
            kv_stream_host_bytes = 0;
            kv_stream_vram_bytes = 0;
        }
    }
    if (!kv_stream_on) {
        const int init_c = kv_grow_on ? std::min(o.max_ctx, kv_grow_init_cells) : o.max_ctx;
        kv_cap_cells = init_c;
        kv_k_cap.assign(static_cast<size_t>(di), init_c);
        kv_v_cap.assign(static_cast<size_t>(di), init_c);
        kv_ik_cap.assign(static_cast<size_t>(di), init_c);
        for (int i = 0; i < di; ++i) {
            kc.push_back(dalloc<uint16_t>(static_cast<size_t>(init_c) * 256));
            vc.push_back(dalloc<uint16_t>(static_cast<size_t>(init_c) * 256));
            ikc.push_back(dalloc<uint16_t>(static_cast<size_t>(init_c) * 128));
        }
        kv_vram_bytes = static_cast<size_t>(di) * static_cast<size_t>(init_c) * kKvLayerRowBytes;
    }
    slots.clear();
    SlotState s0;
    s0.past = 0;
    s0.gdp_S = gdp_S;
    s0.gdp_prev = gdp_prev;
    s0.kc = kc;
    s0.vc = vc;
    s0.ikc = ikc;
    s0.kv_cap_cells = kv_cap_cells;
    s0.kv_k_cap = kv_k_cap;
    s0.kv_v_cap = kv_v_cap;
    s0.kv_ik_cap = kv_ik_cap;
    slots.push_back(std::move(s0));
    num_slots = 1;
    bound_slot = 0;
    const size_t C = CH;
    st_a = dalloc<float>(C * 3 * D); st_b = dalloc<float>(C * 3 * D); st_m = dalloc<float>(C * 3 * D);
    xa = dalloc<float>(C * D); xb = dalloc<float>(C * D); xt = dalloc<float>(C * 4096);
    proj = dalloc<float>(C * 18528); co = dalloc<float>(C * 16896);
    qn = dalloc<float>(C * 24 * 128); kn = dalloc<float>(C * 72 * 128); beta = dalloc<float>(C * 72); decay = dalloc<float>(C * 24);
    gout = dalloc<float>(C * 24 * 64); gu = dalloc<float>(C * 1536);
    qd = dalloc<float>(C * 4096); ikr = dalloc<float>(C * 128); ato = dalloc<float>(C * 4096);
    kd_tmp = dalloc<float>(C * 256); vd_tmp = dalloc<float>(C * 256); ik_tmp = dalloc<float>(C * 128);
    glog = dalloc<float>(C * 512); wts = dalloc<float>(C * 10); zin = dalloc<float>(C * 768);
    eo = dalloc<float>(C * 10 * 768); zr = dalloc<float>(C * 768); zn = dalloc<float>(C * 768);
    ur = dalloc<float>(C * 3072); us = dalloc<float>(C * 3072); um = dalloc<float>(C * 3072); uf = dalloc<float>(C * 3072);
    hbuf = dalloc<float>(C * 12288); xin = dalloc<float>(C * 768); obuf = dalloc<float>(C * 768);
    emb = dalloc<float>(C * 3072); hfin = dalloc<float>(C * 3072);
    if (emb_row_bytes > 0) {
        emb_raw_d = dalloc<uint8_t>(C * emb_row_bytes);
        emb_raw_h = halloc<uint8_t>(static_cast<size_t>(std::max(CH, 4096)) * emb_row_bytes);
    }
    logits = dalloc<float>(static_cast<size_t>(64) * V);
    ids_d = dalloc<int32_t>(C); idx_d = dalloc<int32_t>(C * 10); rows_d = dalloc<int32_t>(C * 10); pos_d = dalloc<int32_t>(C * 10);
    am_d = dalloc<int32_t>(16); sel_d = dalloc<int32_t>(C * 2048);
    qin = dalloc<float>(C * 3072); qi = dalloc<float>(C * 512); wi = dalloc<float>(C * 4);
    // Cap temporary Lightning indexer scores buffer at 64 MiB regardless of max_ctx (128K -> 1M+ safe without OOM!)
    {
        const size_t row_bytes = static_cast<size_t>(std::max(1, o.max_ctx)) * sizeof(float);
        const size_t max_rows = std::max<size_t>(1, (64ull << 20) / row_bytes);
        scores_rows = static_cast<int>(std::min<size_t>(C, max_rows));
        scores = dalloc<float>(static_cast<size_t>(scores_rows) * static_cast<size_t>(o.max_ctx));
    }
    dpart = dalloc<float>(8 * 16 * 32 * 258);
    dsc = dalloc<float>(8 * 16 * 2048);
    topk_sc.hist = dalloc<uint32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::BINS);
    topk_sc.meta = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * 8);
    topk_sc.eq_k = dalloc<uint32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * 2048);
    topk_sc.wg_cgt = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::MAX_G);
    topk_sc.wg_ceq = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::MAX_G);
    topk_sc.wg_gt_off = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::MAX_G);
    topk_sc.wg_eq_off = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::MAX_G);
    topk_sc.gt_total = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS));
    cur = st_a; alt = st_b; st_m_base = st_m;
    if (kv_stream_on) {
        std::fprintf(stderr, "[ncsy] state buffers done, device bytes tracked %.2f GiB (ctx %d, chunk %d, KV=resident %d VRAM/%.1f MiB + %.2f GiB host, scores_rows %d)\n",
                     tracked_bytes / 1073741824.0, o.max_ctx, CH, kv_resident_cells,
                     kv_stream_vram_bytes / 1048576.0, kv_stream_host_bytes / 1073741824.0, scores_rows);
    } else if (kv_grow_on) {
        std::fprintf(stderr, "[ncsy] state buffers done, device bytes tracked %.2f GiB (ctx %d, chunk %d, KV=grow %d/%d cells %.1f MiB, scores_rows %d)\n",
                     tracked_bytes / 1073741824.0, o.max_ctx, CH, kv_cap_cells, o.max_ctx,
                     kv_vram_bytes / 1048576.0, scores_rows);
    } else {
        std::fprintf(stderr, "[ncsy] state buffers done, device bytes tracked %.2f GiB (ctx %d, chunk %d, BF16 KV %.2f GiB, scores_rows %d)\n",
                     tracked_bytes / 1073741824.0, o.max_ctx, CH, kv_vram_bytes / 1073741824.0, scores_rows);
    }
    reset();
}

void Engine::reset() {
    complete_active_promos();
    pending_promos.clear();
    past = 0;
    if (!slots.empty()) slots[static_cast<size_t>(bound_slot)].past = 0;
    kv_stream_high = 0;
    mtp.reset_ring(0);
    for (auto p : gdp_S) q.memset(p, 0, 24 * 64 * 128 * 4);
    for (auto p : gdp_prev) q.memset(p, 0, 3 * 16896 * 4);
    q.wait();
    qc.wait();
    if (kv_stream_on && kv_host_lazy && kv_stream_host_bytes > 0) {
        for (auto& ks : kv_stream) ks.free_host(q, &kv_stream_host_bytes);
    }
    if (kv_grow_on) kv_grow_shrink_reset();
    for (int r = 0; r < kVring; ++r) vring_used[r] = false;
    vbank_used[0] = vbank_used[1] = false;
    for (int r = 0; r < kPfring; ++r) pf_ring_used[r] = false;
    pf_bank_used[0] = pf_bank_used[1] = false;
    pf_early_active = false;
}

void Engine::alloc_extra_slots() {
    const int want = std::max(1, std::min(o.parallel, kMaxParallel));
    if (want <= 1 || slots.empty()) return;
    // Trunk SYCL command graphs bake slot-0 GDP device pointers; disable when >1 slot is active.
    trunk_graph_on = false;
    const size_t gi = slots[0].gdp_S.size();
    const size_t di = slots[0].kc.size();
    const int slot_init_c = kv_grow_on ? std::min(o.max_ctx, kv_grow_init_cells) : o.max_ctx;
    const size_t gdp_bytes = gi * (24ull * 64ull * 128ull + 3ull * 16896ull) * sizeof(float);
    const size_t kv_bytes = di * static_cast<size_t>(slot_init_c) * (256ull + 256ull + 128ull) * sizeof(uint16_t);
    const size_t per_slot_bytes = gdp_bytes + kv_bytes;
    const double per_slot_gib = static_cast<double>(per_slot_bytes) / 1073741824.0;
    const size_t tracked0 = tracked_bytes;
    int built = 1;
    for (int s = 1; s < want; ++s) {
        double fg = free_gib();
        double avail = fg - o.reserve_gib - 0.25;
        if (o.vram_gib > 0.0) avail = std::min(avail, o.vram_gib - tracked_bytes / 1073741824.0 - 0.25);
        if (per_slot_gib > avail) {
            std::fprintf(stderr, "[ncsy] --parallel %d: slot %d needs %.2f GiB (avail %.2f GiB); clamping to %d slot(s)\n",
                         want, s, per_slot_gib, std::max(0.0, avail), built);
            break;
        }
        SlotState st;
        st.past = 0;
        const size_t tracked_before = tracked_bytes;
        try {
            st.gdp_S.reserve(gi);
            st.gdp_prev.reserve(gi);
            for (size_t i = 0; i < gi; ++i) {
                st.gdp_S.push_back(dalloc<float>(24 * 64 * 128));
                st.gdp_prev.push_back(dalloc<float>(3 * 16896));
            }
            st.kc.reserve(di);
            st.vc.reserve(di);
            st.ikc.reserve(di);
            for (size_t i = 0; i < di; ++i) {
                st.kc.push_back(dalloc<uint16_t>(static_cast<size_t>(slot_init_c) * 256));
                st.vc.push_back(dalloc<uint16_t>(static_cast<size_t>(slot_init_c) * 256));
                st.ikc.push_back(dalloc<uint16_t>(static_cast<size_t>(slot_init_c) * 128));
            }
            st.kv_cap_cells = slot_init_c;
            st.kv_k_cap.assign(di, slot_init_c);
            st.kv_v_cap.assign(di, slot_init_c);
            st.kv_ik_cap.assign(di, slot_init_c);
            for (auto p : st.gdp_S) q.memset(p, 0, 24 * 64 * 128 * 4);
            for (auto p : st.gdp_prev) q.memset(p, 0, 3 * 16896 * 4);
            q.wait();
            kv_vram_bytes += kv_bytes;
            slots.push_back(std::move(st));
            ++built;
        } catch (const std::exception& ex) {
            for (auto p : st.gdp_S) sycl::free(p, q);
            for (auto p : st.gdp_prev) sycl::free(p, q);
            for (auto p : st.kc) sycl::free(p, q);
            for (auto p : st.vc) sycl::free(p, q);
            for (auto p : st.ikc) sycl::free(p, q);
            tracked_bytes = tracked_before;
            std::fprintf(stderr, "[ncsy] --parallel %d: slot %d alloc failed (%s); clamping to %d slot(s)\n",
                         want, s, ex.what(), built);
            break;
        }
    }
    num_slots = built;
    const double extra_gib = static_cast<double>(tracked_bytes - tracked0) / 1073741824.0;
    std::fprintf(stderr, "[ncsy] --parallel %d: %d/%d conversation slot(s) ready (%.2f GiB/slot, %.2f GiB extra VRAM)\n",
                 want, num_slots, want, per_slot_gib, extra_gib);
    if (num_slots < want) {
        std::fprintf(stderr, "[ncsy] --parallel %d: reduce --ctx to fit more concurrent slots\n", want);
    }
    if (mtp.rb_ready) mtp_refresh_rollback_slots(*this);
}

void Engine::bind_slot(int s) {
    if (slots.empty() || s < 0 || s >= static_cast<int>(slots.size())) return;
    if (bound_slot >= 0 && bound_slot < static_cast<int>(slots.size())) {
        slots[static_cast<size_t>(bound_slot)].past = past;
    }
    bound_slot = s;
    const SlotState& st = slots[static_cast<size_t>(s)];
    past = st.past;
    gdp_S = st.gdp_S;
    gdp_prev = st.gdp_prev;
    kc = st.kc;
    vc = st.vc;
    ikc = st.ikc;
    kv_cap_cells = st.kv_cap_cells;
    kv_k_cap = st.kv_k_cap;
    kv_v_cap = st.kv_v_cap;
    kv_ik_cap = st.kv_ik_cap;
}

void Engine::reset_slot(int s) {
    if (slots.empty() || s < 0 || s >= static_cast<int>(slots.size())) return;
    complete_active_promos();
    pending_promos.clear();
    SlotState& st = slots[static_cast<size_t>(s)];
    st.past = 0;
    if (s == bound_slot) past = 0;
    for (auto p : st.gdp_S) q.memset(p, 0, 24 * 64 * 128 * 4);
    for (auto p : st.gdp_prev) q.memset(p, 0, 3 * 16896 * 4);
    q.wait();
    qc.wait();
    if (kv_grow_on) kv_grow_shrink_slot(s);
}

bool Engine::trim_one_expert_chunk() {
    for (int ci = static_cast<int>(exp_pool_chunks.size()) - 1; ci >= 0; --ci) {
        ExpPoolChunk& c = exp_pool_chunks[static_cast<size_t>(ci)];
        if (c.trimmed || !c.ptr || c.bytes == 0) continue;
        complete_active_promos();
        pending_promos.clear();
        q.wait();
        qc.wait();
        const uint8_t* lo = c.ptr;
        const uint8_t* hi = c.ptr + c.bytes;
        c.saved_slots.clear();
        int n_evict = 0;
        bool need_pause_async = false;
        std::vector<int> evicted_ids;
        for (auto& kv : vram_classes) {
            const uint32_t cls_key = kv.first;
            auto& vec = kv.second;
            for (size_t si = 0; si < vec.size(); ++si) {
                VramSlot& vs = vec[si];
                if (vs.ptr >= lo && vs.ptr < hi) {
                    const int owner = vs.owner;
                    c.saved_slots.push_back(SavedVramSlot{cls_key, static_cast<int>(si), static_cast<size_t>(vs.ptr - lo), owner});
                    if (owner >= 0) {
                        ExpertEntry& oe = ents[static_cast<size_t>(owner)];
                        if (oe.w1_code == C_E8P4) oe.w1_code = C_E8P;
                        if (oe.w1_code == C_S3K4) oe.w1_code = C_S3K;
                        if (oe.w2_code == C_E8P4) oe.w2_code = C_E8P;
                        if (oe.w2_code == C_S3K4) oe.w2_code = C_S3K;
                        exp_dev[static_cast<size_t>(owner)] = nullptr;
                        exp_slot_idx[static_cast<size_t>(owner)] = -1;
                        exp_miss_cnt[static_cast<size_t>(owner)] = 0;
                        exp_in_promo[static_cast<size_t>(owner)] = 0;
                        if (pool_bytes >= cls_key) pool_bytes -= cls_key;
                        if (n_resident > 0) --n_resident;
                        ++n_evict;
                        evicted_ids.push_back(owner);
                        if (async_ok && !exp_host[static_cast<size_t>(owner)]) need_pause_async = true;
                    }
                    vs.ptr = nullptr;
                    vs.owner = -1;
                }
            }
        }
        if (need_pause_async) {
            kv_grow_paused_async = true;
            kv_grow_prev_cpu_moe = cpu_moe_on;
            async_ok = false;
            cpu_moe_on = true;
        } else if (async_ok && ed_d && !evicted_ids.empty()) {
            std::vector<ExpDev> staged;
            staged.reserve(evicted_ids.size());
            for (int id : evicted_ids) {
                const ExpertEntry& e = ents[static_cast<size_t>(id)];
                const size_t sl = static_cast<size_t>(id / 512);
                ExpDev d{};
                d.ptr = exp_host[static_cast<size_t>(id)];
                d.w2_off = is_gguf ? layer_w2_off[sl] : e.w2_off;
                d.w1_code = static_cast<uint8_t>(is_gguf ? layer_w1_code[sl] : e.w1_code);
                d.w2_code = static_cast<uint8_t>(is_gguf ? layer_w2_code[sl] : e.w2_code);
                d.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
                d.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
                d.vram = 0;
                staged.push_back(d);
            }
            for (size_t i = 0; i < evicted_ids.size(); ++i) {
                q.memcpy(ed_d + evicted_ids[i], &staged[i], sizeof(ExpDev));
            }
            q.wait();
        }
        sycl::free(c.ptr, q);
        tracked_bytes = (tracked_bytes >= c.bytes) ? (tracked_bytes - c.bytes) : 0;
        c.ptr = nullptr;
        c.trimmed = true;
        std::fprintf(stderr, "[ncsy] [kv-grow] trimmed cold expert chunk #%d (%.1f MiB, %d experts evicted, resident=%d)\n",
                     ci, c.bytes / 1048576.0, n_evict, n_resident);
        return true;
    }
    return false;
}

void Engine::restore_trimmed_expert_chunks() {
    int n_chunks_restored = 0, n_exps_restored = 0;
    size_t bytes_restored = 0;
    bool any_still_trimmed = false;
    std::vector<int> restored_ed_ids;
    std::vector<ExpDev> restored_ed_staged;
    for (size_t ci = 0; ci < exp_pool_chunks.size(); ++ci) {
        ExpPoolChunk& c = exp_pool_chunks[ci];
        if (!c.trimmed) continue;
        if (vram_cap_bytes > 0 && (tracked_bytes + c.bytes) > vram_cap_bytes) {
            any_still_trimmed = true;
            continue;
        }
        uint8_t* p = nullptr;
        try { p = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, c.bytes, q)); } catch (...) { p = nullptr; }
        if (!p) {
            any_still_trimmed = true;
            continue;
        }
        c.ptr = p;
        c.trimmed = false;
        tracked_bytes += c.bytes;
        bytes_restored += c.bytes;
        ++n_chunks_restored;
        for (const SavedVramSlot& sv : c.saved_slots) {
            auto it = vram_classes.find(sv.cls_key);
            if (it == vram_classes.end() || sv.slot_idx < 0 || static_cast<size_t>(sv.slot_idx) >= it->second.size()) continue;
            VramSlot& vs = it->second[static_cast<size_t>(sv.slot_idx)];
            vs.ptr = c.ptr + sv.off;
            if (sv.orig_owner >= 0 && exp_dev[static_cast<size_t>(sv.orig_owner)] == nullptr) {
                const int id = sv.orig_owner;
                const size_t bb = is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(id / 512)])
                                          : static_cast<size_t>(ents[static_cast<size_t>(id)].body_bytes);
                if (is_gguf) {
                    if (exp_host[static_cast<size_t>(id)] && exp_host_soa) {
                        q.memcpy(vs.ptr, exp_host[static_cast<size_t>(id)], bb);
                    } else {
                        gguf_stage_expert_host(id, pin[0]);
                        q.memcpy(vs.ptr, pin[0], bb).wait();
                    }
                } else {
                    q.memcpy(vs.ptr, expert_host_ptr(id), bb);
                }
                vs.owner = id;
                vs.last_use = cache_tick;
                vs.hits = 0;
                exp_dev[static_cast<size_t>(id)] = vs.ptr;
                exp_slot_idx[static_cast<size_t>(id)] = sv.slot_idx;
                pool_bytes += sv.cls_key;
                ++n_resident;
                ++n_exps_restored;
                if (ed_d) {
                    const ExpertEntry& e = ents[static_cast<size_t>(id)];
                    const size_t sl = static_cast<size_t>(id / 512);
                    ExpDev d{};
                    d.ptr = vs.ptr;
                    d.w2_off = is_gguf ? layer_w2_off[sl] : e.w2_off;
                    d.w1_code = static_cast<uint8_t>(is_gguf ? layer_w1_code[sl] : e.w1_code);
                    d.w2_code = static_cast<uint8_t>(is_gguf ? layer_w2_code[sl] : e.w2_code);
                    d.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
                    d.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
                    d.vram = 1;
                    restored_ed_ids.push_back(id);
                    restored_ed_staged.push_back(d);
                }
            } else {
                vs.owner = -1;
            }
        }
        c.saved_slots.clear();
    }
    if (n_chunks_restored > 0) {
        for (size_t i = 0; i < restored_ed_ids.size(); ++i) {
            q.memcpy(ed_d + restored_ed_ids[i], &restored_ed_staged[i], sizeof(ExpDev));
        }
        q.wait();
        if (!any_still_trimmed && kv_grow_paused_async && ed_d) {
            bool all_backed = true;
            for (size_t i = 0; i < ents.size(); ++i) {
                if (!exp_dev[i] && !exp_host[i]) { all_backed = false; break; }
            }
            if (all_backed) {
                async_ok = true;
                cpu_moe_on = kv_grow_prev_cpu_moe;
                kv_grow_paused_async = false;
            }
        }
        std::fprintf(stderr, "[ncsy] [kv-grow] restored %d expert chunks (%.1f MiB, %d experts, resident=%d)\n",
                     n_chunks_restored, bytes_restored / 1048576.0, n_exps_restored, n_resident);
    }
}

bool Engine::kv_ensure_capacity(int need_cells) {
    return kv_ensure_slot_capacity(bound_slot, need_cells);
}

bool Engine::kv_ensure_slot_capacity(int s, int need_cells) {
    if (need_cells <= 0) return true;
    if (need_cells > o.max_ctx) return false;
    if (kv_stream_on) return kv_stream_ensure_host(need_cells);
    if (kv_grow_on) return kv_grow_ensure_slot(s, need_cells);
    if (!slots.empty() && s >= 0 && s < static_cast<int>(slots.size())) {
        const SlotState& st = slots[static_cast<size_t>(s)];
        if (st.kc.empty()) return true;
        return need_cells <= st.kv_cap_cells;
    }
    if (kc.empty()) return true;
    return need_cells <= kv_cap_cells;
}

bool Engine::kv_stream_ensure_host(int need_cells) {
    if (!kv_stream_on || kv_stream.empty()) return true;
    if (need_cells > o.max_ctx) return false;
    const int res_c = kv_stream[0].res_cells;
    if (kv_host_lazy && need_cells <= res_c) return true;
    int min_cap = kv_stream[0].host_cap;
    for (const auto& ks : kv_stream) min_cap = std::min(min_cap, ks.host_cap);
    if (need_cells <= min_cap) return true;

    int target = std::max(min_cap, std::max(res_c * 2, 16384));
    while (target < need_cells && target < o.max_ctx) {
        target = (target <= o.max_ctx / 2) ? (target * 2) : o.max_ctx;
    }
    target = std::min(o.max_ctx, std::max(target, (need_cells + 255) & ~255));
    const int exact = std::min(o.max_ctx, (need_cells + 255) & ~255);
    const size_t n_dsa = kv_stream.size();
    if (kv_host_pin_cap > 0) {
        const uint64_t want_b = static_cast<uint64_t>(n_dsa) * static_cast<uint64_t>(target) * kKvLayerRowBytes;
        if (want_b > kv_host_pin_cap) {
            const uint64_t exact_b = static_cast<uint64_t>(n_dsa) * static_cast<uint64_t>(exact) * kKvLayerRowBytes;
            if (exact_b > kv_host_pin_cap) {
                std::fprintf(stderr, "[ncsy] [kv-resident] need %d cells (%.2f GiB) exceeds safe host pin ceiling (%.2f GiB)\n",
                             need_cells, static_cast<double>(exact_b) / 1073741824.0,
                             static_cast<double>(kv_host_pin_cap) / 1073741824.0);
                return false;
            }
            target = exact;
        }
    }

    auto try_grow_all = [&](int tgt) -> bool {
        for (auto& ks : kv_stream) {
            if (!ks.ensure_host(q, tgt, past, &kv_stream_host_bytes)) return false;
        }
        return true;
    };
    if (!try_grow_all(target)) {
        if (exact < target && try_grow_all(exact)) {
            target = exact;
        } else {
            std::fprintf(stderr, "[ncsy] [kv-resident] pinned host allocation failed for %d cells (non-fatal)\n", need_cells);
            return false;
        }
    }
    std::fprintf(stderr, "[ncsy] [kv-resident] pinned host KV grown to %d cells (%.2f GiB pinned, VRAM window %d cells)\n",
                 target, static_cast<double>(kv_stream_host_bytes) / 1073741824.0, res_c);
    return true;
}

bool Engine::kv_grow_ensure(int need_cells) {
    return kv_grow_ensure_slot(bound_slot, need_cells);
}

bool Engine::kv_grow_ensure_slot(int s, int need_cells) {
    if (need_cells > o.max_ctx) return false;
    const bool has_slot = !slots.empty() && s >= 0 && s < static_cast<int>(slots.size());
    auto& s_kc = has_slot ? slots[static_cast<size_t>(s)].kc : kc;
    auto& s_vc = has_slot ? slots[static_cast<size_t>(s)].vc : vc;
    auto& s_ikc = has_slot ? slots[static_cast<size_t>(s)].ikc : ikc;
    int& s_cap = has_slot ? slots[static_cast<size_t>(s)].kv_cap_cells : kv_cap_cells;
    auto& s_k_cap = has_slot ? slots[static_cast<size_t>(s)].kv_k_cap : kv_k_cap;
    auto& s_v_cap = has_slot ? slots[static_cast<size_t>(s)].kv_v_cap : kv_v_cap;
    auto& s_ik_cap = has_slot ? slots[static_cast<size_t>(s)].kv_ik_cap : kv_ik_cap;

    if (s_kc.empty()) return true;
    if (!kv_grow_on) return need_cells <= s_cap;
    if (need_cells <= s_cap) return true;

    int target = std::max(s_cap, kKvGrowMinCells);
    while (target < need_cells && target < o.max_ctx) {
        target = (target <= o.max_ctx / 2) ? (target * 2) : o.max_ctx;
    }
    target = std::min(o.max_ctx, std::max(target, (need_cells + 255) & ~255));
    const int old_cap = s_cap;
    const int slot_past = (!has_slot || s == bound_slot) ? past : slots[static_cast<size_t>(s)].past;

    complete_active_promos();
    pending_promos.clear();
    q.wait();
    qc.wait();

    auto alloc_dev_arr = [&](size_t bytes) -> uint16_t* {
        while (vram_cap_bytes > 0 && (tracked_bytes + bytes) > vram_cap_bytes) {
            if (!trim_one_expert_chunk()) break;
        }
        for (;;) {
            uint16_t* p = nullptr;
            try { p = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, bytes, q)); } catch (...) { p = nullptr; }
            if (p) {
                tracked_bytes += bytes;
                return p;
            }
            if (!trim_one_expert_chunk()) return nullptr;
        }
    };

    auto grow_one = [&](uint16_t*& ptr, int& cap_cur, int dim) -> bool {
        if (cap_cur >= target) return true;
        const size_t row_b = static_cast<size_t>(dim) * sizeof(uint16_t);
        const size_t new_b = static_cast<size_t>(target) * row_b;
        const size_t old_b = static_cast<size_t>(cap_cur) * row_b;
        uint16_t* np = alloc_dev_arr(new_b);
        if (!np) return false;
        if (slot_past > 0 && ptr) {
            const int cp = std::min(slot_past, cap_cur);
            q.memcpy(np, ptr, static_cast<size_t>(cp) * row_b).wait();
        }
        if (ptr) {
            sycl::free(ptr, q);
            tracked_bytes = (tracked_bytes >= old_b) ? (tracked_bytes - old_b) : 0;
            kv_vram_bytes = (kv_vram_bytes >= old_b) ? (kv_vram_bytes - old_b) : 0;
        }
        ptr = np;
        cap_cur = target;
        kv_vram_bytes += new_b;
        return true;
    };

    auto sync_bound = [&]() {
        if (has_slot && s == bound_slot) {
            kc = s_kc;
            vc = s_vc;
            ikc = s_ikc;
            kv_cap_cells = s_cap;
            kv_k_cap = s_k_cap;
            kv_v_cap = s_v_cap;
            kv_ik_cap = s_ik_cap;
        }
    };

    for (size_t i = 0; i < s_kc.size(); ++i) {
        if (!grow_one(s_kc[i], s_k_cap[i], 256) ||
            !grow_one(s_vc[i], s_v_cap[i], 256) ||
            !grow_one(s_ikc[i], s_ik_cap[i], 128)) {
            sync_bound();
            std::fprintf(stderr, "[ncsy] [kv-grow] VRAM OOM growing KV %d -> %d cells at layer %zu\n", old_cap, target, i);
            return false;
        }
    }
    s_cap = target;
    sync_bound();
    if (slots.size() > 1) {
        std::fprintf(stderr, "[ncsy] [kv-grow] expanded VRAM DSA KV (slot %d) %d -> %d cells (%.1f MiB KV, tracked %.2f GiB)\n",
                     s, old_cap, s_cap, kv_vram_bytes / 1048576.0, tracked_bytes / 1073741824.0);
    } else {
        std::fprintf(stderr, "[ncsy] [kv-grow] expanded VRAM DSA KV %d -> %d cells (%.1f MiB KV, tracked %.2f GiB)\n",
                     old_cap, s_cap, kv_vram_bytes / 1048576.0, tracked_bytes / 1073741824.0);
    }
    return true;
}

void Engine::kv_grow_shrink_reset() {
    kv_grow_shrink_slot(bound_slot);
}

void Engine::kv_grow_shrink_slot(int s) {
    const bool has_slot = !slots.empty() && s >= 0 && s < static_cast<int>(slots.size());
    auto& s_kc = has_slot ? slots[static_cast<size_t>(s)].kc : kc;
    auto& s_vc = has_slot ? slots[static_cast<size_t>(s)].vc : vc;
    auto& s_ikc = has_slot ? slots[static_cast<size_t>(s)].ikc : ikc;
    int& s_cap = has_slot ? slots[static_cast<size_t>(s)].kv_cap_cells : kv_cap_cells;
    auto& s_k_cap = has_slot ? slots[static_cast<size_t>(s)].kv_k_cap : kv_k_cap;
    auto& s_v_cap = has_slot ? slots[static_cast<size_t>(s)].kv_v_cap : kv_v_cap;
    auto& s_ik_cap = has_slot ? slots[static_cast<size_t>(s)].kv_ik_cap : kv_ik_cap;

    if (!kv_grow_on || s_kc.empty()) return;
    const int init_c = std::min(o.max_ctx, kv_grow_init_cells);
    bool need_shrink = false;
    for (size_t i = 0; i < s_kc.size(); ++i) {
        if (s_k_cap[i] > init_c || s_v_cap[i] > init_c || s_ik_cap[i] > init_c) { need_shrink = true; break; }
    }
    if (!need_shrink) {
        restore_trimmed_expert_chunks();
        return;
    }
    const int old_cap = s_cap;
    complete_active_promos();
    pending_promos.clear();
    q.wait();
    qc.wait();
    auto shrink_one = [&](uint16_t*& ptr, int& cap_cur, int dim) {
        if (cap_cur <= init_c) return;
        const size_t row_b = static_cast<size_t>(dim) * sizeof(uint16_t);
        const size_t old_b = static_cast<size_t>(cap_cur) * row_b;
        const size_t new_b = static_cast<size_t>(init_c) * row_b;
        if (ptr) {
            sycl::free(ptr, q);
            ptr = nullptr;
            tracked_bytes = (tracked_bytes >= old_b) ? (tracked_bytes - old_b) : 0;
            kv_vram_bytes = (kv_vram_bytes >= old_b) ? (kv_vram_bytes - old_b) : 0;
            cap_cur = 0;
        }
        uint16_t* np = nullptr;
        for (;;) {
            try { np = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, new_b, q)); } catch (...) { np = nullptr; }
            if (np) break;
            if (!trim_one_expert_chunk()) throw std::runtime_error("kv-grow shrink reallocation failed");
        }
        ptr = np;
        cap_cur = init_c;
        tracked_bytes += new_b;
        kv_vram_bytes += new_b;
    };
    for (size_t i = 0; i < s_kc.size(); ++i) {
        shrink_one(s_kc[i], s_k_cap[i], 256);
        shrink_one(s_vc[i], s_v_cap[i], 256);
        shrink_one(s_ikc[i], s_ik_cap[i], 128);
    }
    s_cap = init_c;
    if (has_slot && s == bound_slot) {
        kc = s_kc;
        vc = s_vc;
        ikc = s_ikc;
        kv_cap_cells = s_cap;
        kv_k_cap = s_k_cap;
        kv_v_cap = s_v_cap;
        kv_ik_cap = s_ik_cap;
    }
    if (slots.size() > 1) {
        std::fprintf(stderr, "[ncsy] [kv-grow] shrunk VRAM DSA KV (slot %d) %d -> %d cells on reset (%.1f MiB KV)\n",
                     s, old_cap, s_cap, kv_vram_bytes / 1048576.0);
    } else {
        std::fprintf(stderr, "[ncsy] [kv-grow] shrunk VRAM DSA KV %d -> %d cells on reset (%.1f MiB KV)\n",
                     old_cap, s_cap, kv_vram_bytes / 1048576.0);
    }
    restore_trimmed_expert_chunks();
}

void Engine::kv_stream_rewind(int new_past) {
    if (!kv_stream_on) return;
    if (new_past < kv_stream_high) {
        for (const auto& ks : kv_stream) ks.rewind_ring(q, kv_stream_high, new_past);
        q.wait();
        kv_stream_high = new_past;
    }
}

size_t Engine::pp_bind_arena(uint8_t* base, int C_in, bool bind) {
    const size_t C = static_cast<size_t>(C_in);
    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
        off = (off + 255u) & ~static_cast<size_t>(255u);
        uint8_t* p = base ? (base + off) : nullptr;
        off += bytes;
        return p;
    };
    auto bind_ptr = [&](auto*& dst, size_t count) {
        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(dst)>>;
        uint8_t* p = take(count * sizeof(Elem));
        if (bind) dst = reinterpret_cast<Elem*>(p);
    };
    bind_ptr(st_a, C * 3 * D);
    bind_ptr(st_b, C * 3 * D);
    bind_ptr(st_m, C * 3 * D);
    if (bind) st_m_base = st_m;
    bind_ptr(xa, C * D); bind_ptr(xb, C * D); bind_ptr(xt, C * 4096);
    bind_ptr(proj, C * 18528); bind_ptr(co, C * 16896);
    bind_ptr(qn, C * 24 * 128); bind_ptr(kn, C * 72 * 128); bind_ptr(beta, C * 72); bind_ptr(decay, C * 24);
    bind_ptr(gout, C * 24 * 64); bind_ptr(gu, C * 1536);
    bind_ptr(qd, C * 4096); bind_ptr(ikr, C * 128); bind_ptr(ato, C * 4096);
    bind_ptr(kd_tmp, C * 256); bind_ptr(vd_tmp, C * 256); bind_ptr(ik_tmp, C * 128);
    bind_ptr(glog, C * 512); bind_ptr(wts, C * 10); bind_ptr(zin, C * 768);
    bind_ptr(eo, C * 10 * 768); bind_ptr(zr, C * 768); bind_ptr(zn, C * 768);
    bind_ptr(ur, C * D); bind_ptr(us, C * D); bind_ptr(um, C * D); bind_ptr(uf, C * D);
    bind_ptr(hbuf, C * 12288); bind_ptr(xin, C * 768); bind_ptr(obuf, C * 768);
    bind_ptr(emb, C * D); bind_ptr(hfin, C * D);
    if (hfin_raw) bind_ptr(hfin_raw, C * D);
    if (emb_row_bytes > 0) bind_ptr(emb_raw_d, C * emb_row_bytes);
    bind_ptr(ids_d, C); bind_ptr(idx_d, C * 10); bind_ptr(rows_d, C * 10); bind_ptr(pos_d, C * 10);
    bind_ptr(sel_d, C * 2048);
    bind_ptr(qin, C * D); bind_ptr(qi, C * 512); bind_ptr(wi, C * 4);
    const size_t tcap = 2 * (C * 10 / 8 + 1100);
    bind_ptr(tiles_d, tcap);
    if (bind) tiles_cap = tcap;
    bind_ptr(y1, C * 10 * 4096);
    bind_ptr(xall, C * 10 * 768);
    bind_ptr(xh, (C + 64) * 4096);
    bind_ptr(xq_all, (C * 10 + 64) * 768);
    bind_ptr(sx_all, (C * 10 + 64) * 12);
    bind_ptr(y1q, (C * 10 + 64) * 4096);
    bind_ptr(y1s, (C * 10 + 64) * 64);
    bind_ptr(xq8, (C + 64) * 12288);
    bind_ptr(sx8, (C + 64) * (12288 / 64));
    bind_ptr(rf1_d, C * 10);
    bind_ptr(rf2_d, C * 10);
    return (off + 255u) & ~static_cast<size_t>(255u);
}

bool Engine::pp_borrow_begin(int prompt_len) {
    if (pp_borrowed || !pp_arena || pp_chunk <= CH || prompt_len < 2048 || all_cb) return false;
    // Adaptive borrow: use 2048 (1.66 GiB, ~65ms restore) for 2K..6K prompts, full 4096 (3.31 GiB, ~130ms) for >= 6K prompts!
    const int eff_chunk = (prompt_len >= 6144) ? pp_chunk : std::min(pp_chunk, 2048);
    if (eff_chunk <= CH) return false;
    const size_t use_bytes = std::min(pp_arena_bytes, pp_bind_arena(nullptr, eff_chunk, false));
    const uint8_t* lo = pp_arena;
    const uint8_t* hi = pp_arena + use_bytes;
    size_t disp_tot = 0, disp_unbacked = 0;
    for (size_t i = 0; i < exp_dev.size(); ++i) {
        if (exp_dev[i] >= lo && exp_dev[i] < hi) {
            ++disp_tot;
            if (!exp_host[i] && !exp_page[i]) ++disp_unbacked;
        }
    }
    // Never borrow tail VRAM experts if they lack host RAM backing (would convert VRAM hits into SSD reads!)
    if (disp_tot > 0 && disp_unbacked * 4 > disp_tot) return false;
    complete_active_promos();
    q.wait();
    for (int r = 0; r < kPfring; ++r) pf_ring_used[r] = false;
    pf_bank_used[0] = pf_bank_used[1] = false;
    pf_early_active = false;

    pp_saved_exps.clear();
    for (size_t i = 0; i < exp_dev.size(); ++i) {
        if (exp_dev[i] >= lo && exp_dev[i] < hi) {
            pp_saved_exps.push_back({static_cast<int>(i), exp_dev[i]});
            exp_dev[i] = nullptr;
        }
    }
    pp_saved = PpSavedPtrs{
        CH, tiles_cap,
        st_a, st_b, st_m, st_m_base, xa, xb, xt, proj, co, qn, kn, beta, decay, gout, gu,
        qd, ikr, ato, kd_tmp, vd_tmp, ik_tmp, glog, wts, zin, eo, zr, zn,
        ur, us, um, uf, hbuf, xin, obuf, emb, hfin, hfin_raw, qin, qi, wi,
        y1, xall, sx_all, y1s, sx8,
        xh, xq_all, y1q, xq8,
        ids_d, idx_d, rows_d, pos_d, sel_d,
        rf1_d, rf2_d, emb_raw_d, tiles_d
    };
    pp_bind_arena(pp_arena, eff_chunk, true);
    CH = eff_chunk;
    cur = st_a;
    alt = st_b;
    pp_borrowed = true;
    return true;
}

void Engine::pp_borrow_end() {
    if (!pp_borrowed) return;
    q.wait();
    for (int r = 0; r < kPfring; ++r) pf_ring_used[r] = false;
    pf_bank_used[0] = pf_bank_used[1] = false;
    pf_early_active = false;

    CH = pp_saved.CH;
    tiles_cap = pp_saved.tiles_cap;
    st_a = pp_saved.st_a; st_b = pp_saved.st_b; st_m = pp_saved.st_m; st_m_base = pp_saved.st_m_base;
    xa = pp_saved.xa; xb = pp_saved.xb; xt = pp_saved.xt; proj = pp_saved.proj; co = pp_saved.co;
    qn = pp_saved.qn; kn = pp_saved.kn; beta = pp_saved.beta; decay = pp_saved.decay; gout = pp_saved.gout; gu = pp_saved.gu;
    qd = pp_saved.qd; ikr = pp_saved.ikr; ato = pp_saved.ato;
    kd_tmp = pp_saved.kd_tmp; vd_tmp = pp_saved.vd_tmp; ik_tmp = pp_saved.ik_tmp;
    glog = pp_saved.glog; wts = pp_saved.wts; zin = pp_saved.zin; eo = pp_saved.eo; zr = pp_saved.zr; zn = pp_saved.zn;
    ur = pp_saved.ur; us = pp_saved.us; um = pp_saved.um; uf = pp_saved.uf;
    hbuf = pp_saved.hbuf; xin = pp_saved.xin; obuf = pp_saved.obuf;
    emb = pp_saved.emb; hfin = pp_saved.hfin; hfin_raw = pp_saved.hfin_raw;
    qin = pp_saved.qin; qi = pp_saved.qi; wi = pp_saved.wi;
    y1 = pp_saved.y1; xall = pp_saved.xall; sx_all = pp_saved.sx_all; y1s = pp_saved.y1s; sx8 = pp_saved.sx8;
    xh = pp_saved.xh; xq_all = pp_saved.xq_all; y1q = pp_saved.y1q; xq8 = pp_saved.xq8;
    ids_d = pp_saved.ids_d; idx_d = pp_saved.idx_d; rows_d = pp_saved.rows_d; pos_d = pp_saved.pos_d; sel_d = pp_saved.sel_d;
    rf1_d = pp_saved.rf1_d; rf2_d = pp_saved.rf2_d; emb_raw_d = pp_saved.emb_raw_d; tiles_d = pp_saved.tiles_d;
    cur = st_a;
    alt = st_b;
    pp_borrowed = false;

    // Restore all displaced tail VRAM experts back to their exact original addresses:
    // shadow-pinned experts DMA directly via qc.memcpy() (zero CPU copy, zero disk IO!); others use 2-bank pinned staging!
    const double tr0 = now_s();
    size_t restored_bytes = 0;
    const size_t n = pp_saved_exps.size();
    const int kHalf = kScratch / 2;
    sycl::event bank_ev[2];
    bool bank_used[2] = {false, false};
    int b = 0;
    std::vector<std::pair<int, uint8_t*>> non_pin;
    for (const auto& pr : pp_saved_exps) {
        const int ei = pr.first;
        uint8_t* dst = pr.second;
        if (exp_host[ei]) {
            const size_t bb = ents[ei].body_bytes;
            qc.memcpy(dst, exp_host[ei], bb);
            exp_dev[ei] = dst;
            restored_bytes += bb;
        } else {
            non_pin.push_back(pr);
        }
    }
    const size_t nn = non_pin.size();
    for (size_t i0 = 0; i0 < nn; i0 += static_cast<size_t>(kHalf)) {
        const size_t cnt = std::min<size_t>(static_cast<size_t>(kHalf), nn - i0);
        if (bank_used[b]) bank_ev[b].wait();
        pool->run(static_cast<int>(cnt), [&](int k) {
            const int ei = non_pin[i0 + static_cast<size_t>(k)].first;
            std::memcpy(pin[b * kHalf + k], expert_host_ptr(ei), ents[ei].body_bytes);
        });
        for (size_t k = 0; k < cnt; ++k) {
            const int ei = non_pin[i0 + k].first;
            uint8_t* dst = non_pin[i0 + k].second;
            const size_t bb = ents[ei].body_bytes;
            bank_ev[b] = qc.memcpy(dst, pin[b * kHalf + static_cast<int>(k)], bb);
            exp_dev[ei] = dst;
            restored_bytes += bb;
        }
        bank_used[b] = true;
        b ^= 1;
    }
    qc.wait();
    pp_saved_exps.clear();
    if (restored_bytes > 0) {
        std::fprintf(stderr, "[ncsy] [pp-pool] restored %zu experts (%.2f GiB, %zu direct-pinned) in %.0fms\n",
                     n, restored_bytes / 1073741824.0, n - nn, (now_s() - tr0) * 1000.0);
    }
}

uint8_t* Engine::expert_slab(int slot, int e, const ExpertEntry*& en, int scratch_slot) {
    const int i = slot * 512 + e;
    en = &ents[i];
    if (exp_dev[i]) { ++n_hit; return exp_dev[i]; }
    ++n_miss;
    if (scratch_slot < 0) { scratch_slot = scratch_next; scratch_next = (scratch_next + 1) % 2; }
    uint8_t* d = scratch[scratch_slot];
    q.memcpy(d, sec4 + en->body_off, en->body_bytes);
    return d;
}

static void coeffs(const Engine& E, const std::string& pf_read, const std::string& pf_w, const std::string& pf_r, float a[3], float w[3], float g[3]) {
    if (E.is_gguf) {
        for (int s = 0; s < 3; ++s) {
            a[s] = E.hostf(pf_read, s);
            w[s] = E.hostf(pf_w, s);
            g[s] = E.hostf(pf_r, s);
        }
        return;
    }
    for (int s = 0; s < 3; ++s) {
        a[s] = static_cast<float>(sigm(E.hostf(pf_read, s)));
        w[s] = static_cast<float>(2.0 * sigm(E.hostf(pf_w, s)));
        g[s] = static_cast<float>(1.0 - 0.1 * sigm(-E.hostf(pf_r, s)));
    }
}

// GEMV on a trunk tensor, with the FWHT of the activations (done in place on X) when the tensor stores rotated weights
#define GEMV_T(tn, X, Y, M)                                                                         \
    do {                                                                                            \
        const Tensor& _t = T(tn);                                                                   \
        if (_t.fwht) fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128));                       \
        mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M);                                   \
    } while (0)

static const int g_abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;  // timing experiments only (wrong output)

void Engine::gdp_layer(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".attention.";
    const int gi = gdp_idx.at(lid);
    double tt = now_s();
    if (has(pf + "w_gdp_in.weight")) {
        GEMV_T(pf + "w_gdp_in.weight", xa, proj, Tn);
    } else {
        // Split GGUF GDP input projections: wq(3072), wk(9216), wv(4608), wgate(1536), wdecay(24), wbeta(72) = 18528
        // Quantize xa ONCE and share across all IQ/R4/SOA/Xe2 projections; when gemm2_jobs is enabled, run same-format groups in 1 launch!
        static const char* const kParts[6] = {"wq.weight", "wk.weight", "wv.weight", "wgate.weight", "wdecay.weight", "wbeta.weight"};
        static const int kOffs[6] = {0, 3072, 12288, 16896, 18432, 18456};
        bool quantized = false;
        bool xe2_q8k = false;
        bool xe2_q80 = false;
        const Tensor* pt[6];
        float* pdst[6];
        bool done[6] = {false, false, false, false, false, false};
        for (int p = 0; p < 6; ++p) {
            pt[p] = &T(pf + kParts[p]);
            pdst[p] = (Tn == 1) ? (proj + kOffs[p]) : (y1 + static_cast<size_t>(Tn) * static_cast<size_t>(kOffs[p]));
        }
        if (xe2.gemm2_jobs_on) {
            for (int i = 0; i < 6; ++i) {
                if (done[i] || pt[i]->fwht || !is_xe2_jobs_code(pt[i]->code)) continue;
                const int code = pt[i]->code;
                const int K = pt[i]->cols;
                Xe2State::JobSpec specs[6];
                int idx_map[6];
                int nj = 0;
                for (int j = i; j < 6; ++j) {
                    if (!done[j] && !pt[j]->fwht && pt[j]->code == code && pt[j]->cols == K) {
                        specs[nj] = Xe2State::JobSpec{pt[j]->dev, pdst[j], pt[j]->rows};
                        idx_map[nj] = j;
                        ++nj;
                    }
                }
                if (nj >= 2) {
                    if (xe2_uses_q8_0(code)) {
                        if (!xe2_q80) { xe2.quantize_q80(q, xa, Tn, K); xe2_q80 = true; }
                    } else {
                        if (!xe2_q8k) { xe2.quantize_q8k(q, xa, Tn, K); xe2_q8k = true; }
                    }
                    if (xe2.gemm2_jobs_prequant(q, qc, code, specs, nj, Tn, K)) {
                        for (int k = 0; k < nj; ++k) done[idx_map[k]] = true;
                    }
                }
            }
        }
        auto run_part = [&](int p, float* dst) {
            const Tensor& t = *pt[p];
            if (is_xe2_iq(t.code)) {
                if (xe2_uses_q8_0(t.code)) {
                    if (!xe2_q80) { xe2.quantize_q80(q, xa, Tn, t.cols); xe2_q80 = true; }
                } else {
                    if (!xe2_q8k) { xe2.quantize_q8k(q, xa, Tn, t.cols); xe2_q8k = true; }
                }
                xe2.iq_gemm_prequant(q, t.code, t.dev, dst, Tn, t.rows, t.cols);
            } else if (is_r4_soa(t.code) || is_native_soa(t.code)) {
                if (Tn == 1) {
                    if (!quantized) {
                        iq_quant_x(q, xa, 1, t.cols, iq_qraw, nullptr, nullptr);
                        quantized = true;
                    }
                    iq_esimd_dense(q, t.code, t.dev, t.rows, t.cols, 1, iq_qraw, nullptr, nullptr, dst, iq_tbl);
                } else {
                    if (!quantized) {
                        iq_quant_x(q, xa, Tn, t.cols, nullptr, iq_qt8, nullptr);
                        quantized = true;
                    }
                    iq_esimd_dense(q, t.code, t.dev, t.rows, t.cols, Tn, nullptr, iq_qt8, nullptr, dst, iq_tbl);
                }
            } else {
                mm(t.code, t.dev, t.rows, t.cols, xa, dst, Tn);
            }
        };
        for (int p = 0; p < 6; ++p) {
            if (!done[p]) run_part(p, pdst[p]);
        }
        if (Tn > 1) pack_gdp6_f32(q, y1, proj, Tn);
    }
    tick("gdp_in", tt); tt = now_s();
    static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;  // timing experiments only (wrong output)
    if (!(Tn == 1 && (abl & 16))) {
        const Tensor& wc = T(pf + "w_conv1d.weight");
        if (multi_slots != nullptr) {
            for (int b = 0; b < Tn; ++b) {
                const int s = multi_slots[b];
                if (wc.code == C_F32) gdp_conv_f32(q, proj + static_cast<size_t>(b) * 18528, 18528, slots[static_cast<size_t>(s)].gdp_prev[gi], reinterpret_cast<const float*>(wc.dev), co + static_cast<size_t>(b) * 16896, 1, 16896);
                else gdp_conv(q, proj + static_cast<size_t>(b) * 18528, 18528, slots[static_cast<size_t>(s)].gdp_prev[gi], reinterpret_cast<const uint16_t*>(wc.dev), co + static_cast<size_t>(b) * 16896, 1, 16896);
            }
            gdp_prep(q, co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, Tn);
            tick("gdp_conv_prep", tt); tt = now_s();
            for (int b = 0; b < Tn; ++b) {
                const int s = multi_slots[b];
                gdp_scan_esimd(q, slots[static_cast<size_t>(s)].gdp_S[gi],
                               qn + static_cast<size_t>(b) * 24 * 128,
                               kn + static_cast<size_t>(b) * 72 * 128,
                               co + static_cast<size_t>(b) * 16896,
                               beta + static_cast<size_t>(b) * 72,
                               decay + static_cast<size_t>(b) * 24,
                               gout + static_cast<size_t>(b) * 24 * 64, 1);
            }
            tick("gdp_scan", tt); tt = now_s();
        } else {
            const bool rec = record_hist && mtp.rb_ready && Tn <= MtpState::HIST_SLOTS;
            if (rec) {
                if (wc.code == C_F32) gdp_conv_hist_f32(q, proj, 18528, gdp_prev[gi], mtp.gdp_prev_hist[gi], reinterpret_cast<const float*>(wc.dev), co, Tn, 16896);
                else gdp_conv_hist(q, proj, 18528, gdp_prev[gi], mtp.gdp_prev_hist[gi], reinterpret_cast<const uint16_t*>(wc.dev), co, Tn, 16896);
                gdp_prep(q, co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, Tn);
                gdp_scan_hist_esimd(q, gdp_S[gi], mtp.gdp_S_hist[gi], qn, kn, co, beta, decay, gout, Tn);
            } else {
                if (wc.code == C_F32) gdp_conv_f32(q, proj, 18528, gdp_prev[gi], reinterpret_cast<const float*>(wc.dev), co, Tn, 16896);
                else gdp_conv(q, proj, 18528, gdp_prev[gi], reinterpret_cast<const uint16_t*>(wc.dev), co, Tn, 16896);
                gdp_prep(q, co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, Tn);
                tick("gdp_conv_prep", tt); tt = now_s();
                gdp_scan_esimd(q, gdp_S[gi], qn, kn, co, beta, decay, gout, Tn);
                tick("gdp_scan", tt); tt = now_s();
            }
        }
        gdp_post(q, gout, proj, 18528, reinterpret_cast<const float*>(T(pf + "o_norm.weight").dev), gu, Tn);
    }
    GEMV_T(pf + "wo.weight", gu, um, Tn);
    tick("gdp_wo", tt);
}

void Engine::dsa_layer(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".attention.";
    const int di = dsa_idx.at(lid);
    double tt = now_s();
    // xa holds the raw normalized input; wq only needs a rotated copy if fwht is set
    bool xa_quantized = false;
    bool xa_xe2_q8k = false;
    bool xa_xe2_q80 = false;
    auto run_xa_proj = [&](const Tensor& t, float* dst) {
        if (!t.fwht && is_xe2_iq(t.code)) {
            if (xe2_uses_q8_0(t.code)) {
                if (!xa_xe2_q80) { xe2.quantize_q80(q, xa, Tn, t.cols); xa_xe2_q80 = true; }
            } else {
                if (!xa_xe2_q8k) { xe2.quantize_q8k(q, xa, Tn, t.cols); xa_xe2_q8k = true; }
            }
            xe2.iq_gemm_prequant(q, t.code, t.dev, dst, Tn, t.rows, t.cols);
        } else if (!t.fwht && (is_r4_soa(t.code) || is_native_soa(t.code))) {
            if (Tn == 1) {
                if (!xa_quantized) {
                    iq_quant_x(q, xa, 1, t.cols, iq_qraw, nullptr, nullptr);
                    xa_quantized = true;
                }
                iq_esimd_dense(q, t.code, t.dev, t.rows, t.cols, 1, iq_qraw, nullptr, nullptr, dst, iq_tbl);
            } else {
                if (!xa_quantized) {
                    iq_quant_x(q, xa, Tn, t.cols, nullptr, iq_qt8, nullptr);
                    xa_quantized = true;
                }
                iq_esimd_dense(q, t.code, t.dev, t.rows, t.cols, Tn, nullptr, iq_qt8, nullptr, dst, iq_tbl);
            }
        } else if (t.fwht) {
            q.memcpy(xt, xa, sizeof(float) * static_cast<size_t>(Tn) * D);
            fwht128(q, xt, static_cast<size_t>(Tn) * (t.cols / 128));
            mm(t.code, t.dev, t.rows, t.cols, xt, dst, Tn);
        } else {
            mm(t.code, t.dev, t.rows, t.cols, xa, dst, Tn);
        }
    };
    {
        const Tensor& t_wq = T(pf + "wq.weight");
        const Tensor& t_wk = T(pf + "wk.weight");
        const Tensor& t_wv = T(pf + "wv.weight");
        const Tensor& t_ik = T(pf + "indexer.wk.weight");
        const Tensor* dsa_t[4] = {&t_wq, &t_wk, &t_wv, &t_ik};
        float* dsa_y[4] = {qd, kd_tmp, vd_tmp, ikr};
        bool dsa_done[4] = {false, false, false, false};
        if (xe2.gemm2_jobs_on) {
            for (int i = 0; i < 4; ++i) {
                if (dsa_done[i] || dsa_t[i]->fwht || !is_xe2_jobs_code(dsa_t[i]->code)) continue;
                const int code = dsa_t[i]->code;
                const int K = dsa_t[i]->cols;
                Xe2State::JobSpec specs[4];
                int idx_map[4];
                int nj = 0;
                for (int j = i; j < 4; ++j) {
                    if (!dsa_done[j] && !dsa_t[j]->fwht && dsa_t[j]->code == code && dsa_t[j]->cols == K) {
                        specs[nj] = Xe2State::JobSpec{dsa_t[j]->dev, dsa_y[j], dsa_t[j]->rows};
                        idx_map[nj] = j;
                        ++nj;
                    }
                }
                if (nj >= 2) {
                    if (xe2_uses_q8_0(code)) {
                        if (!xa_xe2_q80) { xe2.quantize_q80(q, xa, Tn, K); xa_xe2_q80 = true; }
                    } else {
                        if (!xa_xe2_q8k) { xe2.quantize_q8k(q, xa, Tn, K); xa_xe2_q8k = true; }
                    }
                    if (xe2.gemm2_jobs_prequant(q, qc, code, specs, nj, Tn, K)) {
                        for (int k = 0; k < nj; ++k) dsa_done[idx_map[k]] = true;
                    }
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (!dsa_done[i]) run_xa_proj(*dsa_t[i], dsa_y[i]);
        }
    }
    layernorm_rows(q, ikr, reinterpret_cast<const float*>(T(pf + "indexer.k_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.k_norm.bias").dev),
                   ik_tmp, Tn, 128, 1e-6f);
    if (multi_slots != nullptr) {
        bool any_sparse = false;
        for (int b = 0; b < Tn; ++b) {
            const SlotState& st = slots[static_cast<size_t>(multi_slots[b])];
            const size_t sp = static_cast<size_t>(st.past);
            f32_to_bf16(q, kd_tmp + static_cast<size_t>(b) * 256, st.kc[di] + sp * 256, 256);
            f32_to_bf16(q, vd_tmp + static_cast<size_t>(b) * 256, st.vc[di] + sp * 256, 256);
            f32_to_bf16(q, ik_tmp + static_cast<size_t>(b) * 128, st.ikc[di] + sp * 128, 128);
            if (st.past + 1 > 2048) any_sparse = true;
        }
        tick("dsa_qkv", tt); tt = now_s();
        if (any_sparse) {
            layernorm_rows(q, xa, reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.bias").dev), qin, Tn, D, 1e-6f);
            { const Tensor& t = T(pf + "indexer.wq_b.weight"); mm(t.code, t.dev, t.rows, t.cols, qin, qi, Tn); }
            { const Tensor& t = T(pf + "indexer.weights_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, wi, Tn); }
            scale_inplace(q, wi, static_cast<size_t>(Tn) * 4, 0.04419417382415922f);  // 512^-0.5
            for (int b = 0; b < Tn; ++b) {
                const SlotState& st = slots[static_cast<size_t>(multi_slots[b])];
                if (st.past + 1 > 2048) {
                    dsa_scores(q, qi + static_cast<size_t>(b) * 512, wi + static_cast<size_t>(b) * 4,
                               st.ikc[di], scores, static_cast<size_t>(o.max_ctx), 1, st.past);
                    dsa_topk(q, scores, static_cast<size_t>(o.max_ctx), sel_d + static_cast<size_t>(b) * 2048,
                             1, st.past, 2048, &topk_sc);
                }
            }
        }
        tick("dsa_indexer", tt); tt = now_s();
        static const bool old_dsa = std::getenv("NCSY_OLD_DSA") != nullptr;
        for (int b = 0; b < Tn; ++b) {
            const SlotState& st = slots[static_cast<size_t>(multi_slots[b])];
            const int32_t* sel_b = (st.past + 1 > 2048) ? (sel_d + static_cast<size_t>(b) * 2048) : nullptr;
            if (!old_dsa) {
                dsa_attn_decode2(q, qd + static_cast<size_t>(b) * 4096, st.kc[di], st.vc[di], sel_b, 2048,
                                 ato + static_cast<size_t>(b) * 4096, st.past, dsc, dpart);
            } else {
                dsa_attn_decode(q, qd + static_cast<size_t>(b) * 4096, st.kc[di], st.vc[di], sel_b, 2048,
                                ato + static_cast<size_t>(b) * 4096, st.past, dpart);
            }
        }
        tick("dsa_attn", tt); tt = now_s();
        GEMV_T(pf + "wo.weight", ato, um, Tn);
        tick("dsa_wo", tt);
        return;
    }
    if (!kv_stream_on) {
        uint16_t* Kp = kc[di] + static_cast<size_t>(past) * 256;
        uint16_t* Vp = vc[di] + static_cast<size_t>(past) * 256;
        uint16_t* IKp = ikc[di] + static_cast<size_t>(past) * 128;
        f32_to_bf16(q, kd_tmp, Kp, static_cast<size_t>(Tn) * 256);
        f32_to_bf16(q, vd_tmp, Vp, static_cast<size_t>(Tn) * 256);
        f32_to_bf16(q, ik_tmp, IKp, static_cast<size_t>(Tn) * 128);
    } else {
        const KvStreamLayer& ks = kv_stream[static_cast<size_t>(di)];
        if (ks.host_cap == 0) {
            // Lazy mode, context fits 100% inside VRAM hot window (identity-mapped, 0 host RAM, 0 PCIe traffic)
            f32_to_bf16(q, kd_tmp, ks.d_res_kc + static_cast<size_t>(past) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, vd_tmp, ks.d_res_vc + static_cast<size_t>(past) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, ik_tmp, ks.d_res_ikc + static_cast<size_t>(past) * 128, static_cast<size_t>(Tn) * 128);
        } else if (Tn == 1) {
            // Decode single token: write BF16 into VRAM hot slot + stream-ordered copy to authoritative pinned host USM
            const int slot = (past < ks.sink_cells) ? past : (ks.sink_cells + ((past - ks.sink_cells) & ks.recent_mask));
            uint16_t* dk = ks.d_res_kc + static_cast<size_t>(slot) * 256;
            uint16_t* dv = ks.d_res_vc + static_cast<size_t>(slot) * 256;
            uint16_t* di_p = ks.d_res_ikc + static_cast<size_t>(slot) * 128;
            f32_to_bf16(q, kd_tmp, dk, 256);
            f32_to_bf16(q, vd_tmp, dv, 256);
            f32_to_bf16(q, ik_tmp, di_p, 128);
            q.memcpy(ks.h_kc + static_cast<size_t>(past) * 256, dk, kKvKRowBytes);
            q.memcpy(ks.h_vc + static_cast<size_t>(past) * 256, dv, kKvVRowBytes);
            q.memcpy(ks.h_ikc + static_cast<size_t>(past) * 128, di_p, kKvIkRowBytes);
        } else if (kv_host_dma && kv_stage.valid()) {
            // Bulk prompt append: convert in VRAM stage + stream-ordered bulk D2H unstage_to_host + D2D hot-window mirror
            for (int off = 0; off < Tn; off += kv_stage.cap_rows) {
                const int cnt = std::min(kv_stage.cap_rows, Tn - off);
                f32_to_bf16(q, kd_tmp + static_cast<size_t>(off) * 256, kv_stage.d_kc, static_cast<size_t>(cnt) * 256);
                f32_to_bf16(q, vd_tmp + static_cast<size_t>(off) * 256, kv_stage.d_vc, static_cast<size_t>(cnt) * 256);
                f32_to_bf16(q, ik_tmp + static_cast<size_t>(off) * 128, kv_stage.d_ikc, static_cast<size_t>(cnt) * 128);
                kv_stage.unstage_to_host(q, ks, past + off, cnt);
            }
        } else {
            f32_to_bf16(q, kd_tmp, ks.h_kc + static_cast<size_t>(past) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, vd_tmp, ks.h_vc + static_cast<size_t>(past) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, ik_tmp, ks.h_ikc + static_cast<size_t>(past) * 128, static_cast<size_t>(Tn) * 128);
            ks.mirror_from_stage(q, ks.h_kc + static_cast<size_t>(past) * 256,
                                 ks.h_vc + static_cast<size_t>(past) * 256,
                                 ks.h_ikc + static_cast<size_t>(past) * 128, past, Tn);
        }
    }
    tick("dsa_qkv", tt); tt = now_s();
    const int kvlen = past + Tn;
    const bool use_stream_view = kv_stream_on && (kvlen > kv_stream[static_cast<size_t>(di)].res_cells);
    const uint16_t* flat_k = kv_stream_on ? kv_stream[static_cast<size_t>(di)].d_res_kc : kc[di];
    const uint16_t* flat_v = kv_stream_on ? kv_stream[static_cast<size_t>(di)].d_res_vc : vc[di];
    const uint16_t* flat_ik = kv_stream_on ? kv_stream[static_cast<size_t>(di)].d_res_ikc : ikc[di];
    KvStreamView k_sv{}, v_sv{}, ik_sv{};
    if (use_stream_view) {
        const KvStreamLayer& ks = kv_stream[static_cast<size_t>(di)];
        const int recent_lo = std::max(ks.sink_cells, kvlen - ks.recent_cells);
        k_sv = KvStreamView{ks.h_kc, ks.d_res_kc, ks.sink_cells, ks.recent_mask, recent_lo};
        v_sv = KvStreamView{ks.h_vc, ks.d_res_vc, ks.sink_cells, ks.recent_mask, recent_lo};
        ik_sv = KvStreamView{ks.h_ikc, ks.d_res_ikc, ks.sink_cells, ks.recent_mask, recent_lo};
    }
    const int32_t* sel = nullptr;
    if (kvlen > 2048) {
        layernorm_rows(q, xa, reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.bias").dev), qin, Tn, D, 1e-6f);
        { const Tensor& t = T(pf + "indexer.wq_b.weight"); mm(t.code, t.dev, t.rows, t.cols, qin, qi, Tn); }
        { const Tensor& t = T(pf + "indexer.weights_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, wi, Tn); }
        scale_inplace(q, wi, static_cast<size_t>(Tn) * 4, 0.04419417382415922f);  // 512^-0.5
        for (int t0 = 0; t0 < Tn; t0 += scores_rows) {
            const int tn = std::min(scores_rows, Tn - t0);
            if (use_stream_view) {
                dsa_scores_streamed(q, qi + static_cast<size_t>(t0) * 512, wi + static_cast<size_t>(t0) * 4, ik_sv, scores, static_cast<size_t>(o.max_ctx), tn, past + t0);
            } else {
                dsa_scores(q, qi + static_cast<size_t>(t0) * 512, wi + static_cast<size_t>(t0) * 4, flat_ik, scores, static_cast<size_t>(o.max_ctx), tn, past + t0);
            }
            dsa_topk(q, scores, static_cast<size_t>(o.max_ctx), sel_d + static_cast<size_t>(t0) * 2048, tn, past + t0, 2048, &topk_sc);
        }
        sel = sel_d;
    }
    tick("dsa_indexer", tt); tt = now_s();
    static const int abl2 = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
    static const bool old_dsa = std::getenv("NCSY_OLD_DSA") != nullptr;
    if (Tn == 1 && (abl2 & 64)) {}
    else if (use_stream_view) {
        if (Tn == 1 && !old_dsa) dsa_attn_decode2_streamed(q, qd, k_sv, v_sv, sel, 2048, ato, past, dsc, dpart);
        else if (Tn >= 2 && Tn <= 8 && !old_dsa) dsa_attn_verify2_streamed(q, qd, k_sv, v_sv, sel, 2048, ato, past, Tn, dsc, dpart);
        else if (Tn == 1) dsa_attn_decode_streamed(q, qd, k_sv, v_sv, sel, 2048, ato, past, dpart);
        else dsa_attn_streamed(q, qd, k_sv, v_sv, sel, 2048, ato, Tn, past);
    }
    else if (Tn == 1 && !old_dsa) dsa_attn_decode2(q, qd, flat_k, flat_v, sel, 2048, ato, past, dsc, dpart);
    else if (Tn >= 2 && Tn <= 8 && !old_dsa) {
        // Single-launch multi-row bit-exact verify attention (matches T=1 dsa_attn_decode2 bit-for-bit!)
        dsa_attn_verify2(q, qd, flat_k, flat_v, sel, 2048, ato, past, Tn, dsc, dpart);
    }
    else if (Tn == 1) dsa_attn_decode(q, qd, flat_k, flat_v, sel, 2048, ato, past, dpart);
    else dsa_attn(q, qd, flat_k, flat_v, sel, 2048, ato, Tn, past);
    tick("dsa_attn", tt); tt = now_s();
    GEMV_T(pf + "wo.weight", ato, um, Tn);
    tick("dsa_wo", tt);
}

void Engine::dense_ffn(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".ffn.ffn.";
    GEMV_T(pf + "w1.weight", xb, hbuf, Tn);
    relu2(q, hbuf, static_cast<size_t>(Tn) * T(pf + "w1.weight").rows);
    GEMV_T(pf + "w2.weight", hbuf, uf, Tn);
}

void Engine::moe_layer_simple(int lid, int Tn) {
    // xa = routed-expert input (shortcut reader on the pre-mixer state), xb = shared-expert input
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    double t0 = now_s();
    route_moe(pf, xa, Tn);
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
    std::vector<int32_t> idx(static_cast<size_t>(Tn) * 10);
    q.memcpy(idx.data(), idx_d, idx.size() * 4).wait();
    tick("moe_route", t0);
    t0 = now_s();
    if (Tn == 1 && uniform_flags) {
        const ExpertEntry* en[10];
        uint8_t* slab[10];
        for (int j = 0; j < 10; ++j) slab[j] = expert_slab(slot, idx[j], en[j], j);
        for (int j = 0; j < 10; ++j) {
            items_h[j] = MultiItem{slab[j], xin10 + j * 768, h10 + j * 4096, en[j]->w1_code, 0};
            items_h[10 + j] = MultiItem{slab[j] + en[j]->w2_off, h10 + j * 4096, eo + j * 768, en[j]->w2_code, 0};
        }
        q.memcpy(items_d, items_h, 20 * sizeof(MultiItem));
        replicate_row(q, zin, xin10, 10, 768);
        uint32_t m1 = 0, m2 = 0;  // MXFP4 expert slabs are NOT rotated even though the pack sets flags=3 on every slab (found by nc-cuda)
        for (int j = 0; j < 10; ++j) {
            if ((en[j]->flags & 1) && en[j]->w1_code != C_MXFP4) m1 |= 1u << j;
            if ((en[j]->flags & 2) && en[j]->w2_code != C_MXFP4) m2 |= 1u << j;
        }
        fwht128(q, xin10, 10 * 6, m1, 6);
        gemv_multi(q, items_d, 10, 4096, 768, e8p);
        relu2(q, h10, 10 * 4096);
        fwht128(q, h10, 10 * 32, m2, 32);
        gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
    } else {
    // group (t,j) by expert; one upload of all row/position lists, then no host waits between experts (in-order queue)
    std::vector<std::vector<int32_t>> byexp(512);
    for (int t = 0; t < Tn; ++t) for (int j = 0; j < 10; ++j) byexp[idx[static_cast<size_t>(t) * 10 + j]].push_back(t * 10 + j);
    std::vector<int32_t> rows_all, pos_all;
    rows_all.reserve(static_cast<size_t>(Tn) * 10);
    pos_all.reserve(static_cast<size_t>(Tn) * 10);
    std::vector<int> off(513, 0);
    for (int e = 0; e < 512; ++e) {
        off[e] = static_cast<int>(rows_all.size());
        for (int p : byexp[e]) { rows_all.push_back(p / 10); pos_all.push_back(p); }
    }
    off[512] = static_cast<int>(rows_all.size());
    q.memcpy(rows_d, rows_all.data(), rows_all.size() * 4);
    q.memcpy(pos_d, pos_all.data(), pos_all.size() * 4);
    int miss_slot = 0;
    for (int e = 0; e < 512; ++e) {
        const int R = off[e + 1] - off[e];
        if (R == 0) continue;
        const ExpertEntry* en;
        const uint8_t* slab = expert_slab(slot, e, en, exp_dev[slot * 512 + e] ? -1 : (miss_slot++ % kScratch));
        gather_rows(q, zin, rows_d + off[e], xin, R, 768);
        if ((en->flags & 1) && en->w1_code != C_MXFP4) fwht128(q, xin, static_cast<size_t>(R) * 6);
        mm(en->w1_code, slab, 4096, 768, xin, hbuf, R);
        relu2(q, hbuf, static_cast<size_t>(R) * 4096);
        if ((en->flags & 2) && en->w2_code != C_MXFP4) fwht128(q, hbuf, static_cast<size_t>(R) * 32);
        mm(en->w2_code, slab + en->w2_off, 768, 4096, hbuf, obuf, R);
        scatter_rows(q, obuf, pos_d + off[e], eo, R, 768);
    }
    q.wait();
    }
    tick("moe_experts", t0);
    t0 = now_s();
    moe_combine(q, eo, wts, zr, Tn);
    rms_rows(q, zr, has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr, zn, Tn, 768, 1e-5f);
    { const Tensor& t = T(pf + "routed_expert_up_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, zn, ur, Tn); }
    GEMV_T(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
    relu2(q, hbuf, static_cast<size_t>(Tn) * T(pf + "shared_experts.w1.weight").rows);
    GEMV_T(pf + "shared_experts.w2.weight", hbuf, us, Tn);
    add_inplace(q, ur, us, static_cast<size_t>(Tn) * D);
    q.memcpy(uf, ur, sizeof(float) * static_cast<size_t>(Tn) * D);
    tick("moe_shared", t0);
}

void Engine::touch_vram_expert(int i) {
    const int si = exp_slot_idx[i];
    if (si < 0) return;
    auto it = vram_classes.find(slab_class(i));
    if (it == vram_classes.end()) return;
    VramSlot& s = it->second[static_cast<size_t>(si)];
    s.last_use = cache_tick;
    if (s.hits < 65535u) ++s.hits;
    heat_add(i, 1.0);
}

void Engine::record_miss_expert(int i) {
    if (adaptive_on()) {
        heat_add(i, 1.0);
        if (exp_dev[i] == nullptr && !exp_in_promo[i] && !miss_seen[static_cast<size_t>(i)]) {
            miss_seen[static_cast<size_t>(i)] = 1;
            miss_list.push_back(i);
        }
        return;
    }
    if (!dyn_cache || exp_dev[i] != nullptr || exp_in_promo[i]) return;
    ++exp_miss_cnt[i];
    // Promote after 2 misses (strong temporal locality during generation) when the size class has VRAM slots
    if (exp_miss_cnt[i] >= 2u && pending_promos.size() < 4) {
        const uint32_t ck = slab_class(i);
        auto it = vram_classes.find(ck);
        if (it != vram_classes.end() && it->second.size() >= 8) {
            exp_in_promo[i] = 1;
            pending_promos.push_back(PromoReq{i, ck});
        }
    }
}

void Engine::heat_init() {
    if (!adaptive_cache || !dyn_cache || ents.empty() || n_resident == 0 || n_resident == static_cast<int>(ents.size())) return;
    exp_heat.assign(ents.size(), 0.0);
    miss_seen.assign(ents.size(), 0);
    moved.assign(ents.size(), 0);
    // Seed: the steady-state heat of an expert that is routed with its prior probability (10 of 512 per token and layer).
    const double steady = heat_half / 0.6931471805599453;
    for (size_t l = 0; l * 512 < ents.size(); ++l) {
        const size_t b = l * 512, e = std::min(ents.size(), b + 512);
        double sum = 0.0;
        for (size_t i = b; i < e && i < prior.size(); ++i) sum += std::max(0.f, prior[i]);
        for (size_t i = b; i < e; ++i)
            exp_heat[i] = steady * (sum > 0.0 ? 10.0 * std::max(0.f, prior[i]) / sum : 10.0 / 512.0);
    }
    for (auto& p : promo_pin) p = halloc<uint8_t>(scratch_bytes);
    if (!is_gguf)
        for (const auto& kv : vram_classes)
            for (int k = 0; k < kPromoPin; ++k)
                if (auto* p = static_cast<uint8_t*>(sycl::malloc_host(kv.first, q))) spare_slabs[kv.first].push_back(p);
    std::fprintf(stderr, "[ncsy] adaptive expert cache: on (half-life %.0f tokens, %d swaps per pass, %d after a prompt)\n",
                 heat_half, promo_step, promo_bulk);
}

void Engine::heat_advance(int tokens) {
    if (exp_heat.empty()) return;
    heat_time += tokens;
    if (heat_time > 512.0 * heat_half) {
        const double k = std::exp2(-heat_time / heat_half);
        for (double& h : exp_heat) h *= k;
        heat_time = 0.0;
    }
    heat_gain = std::exp2(heat_time / heat_half);
}

// Pair the hottest candidates with the coldest resident experts of the same slab size. `idle`: no kernel is in flight,
// so an expert used in the last pass may go as well. A victim keeps its RAM copy or trades places with the candidate.
void Engine::pick_swaps(std::vector<int>& cands, size_t max_n, bool idle, std::vector<Swap>& out) {
    out.clear();
    if (cands.empty() || max_n == 0) return;
    const size_t keep = std::min(cands.size(), max_n * 2);
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep), cands.end(),
                      [&](int a, int b) { return exp_heat[a] != exp_heat[b] ? exp_heat[a] > exp_heat[b] : a < b; });
    cands.resize(keep);
    std::unordered_map<uint32_t, std::vector<int>> by_class;
    for (int c : cands) by_class[slab_class(c)].push_back(c);
    std::vector<std::pair<double, int>> vic;
    for (auto& kv : by_class) {
        auto it = vram_classes.find(kv.first);
        if (it == vram_classes.end()) continue;
        const auto& vec = it->second;
        vic.clear();
        for (size_t s = 0; s < vec.size(); ++s) {
            const int o = vec[s].owner;
            if (!vec[s].ptr || o < 0 || (is_gguf && !backed(o))) continue;
            const ExpertEntry& oe = ents[static_cast<size_t>(o)];
            if (oe.w1_code == C_E8P4 || oe.w1_code == C_S3K4 || oe.w2_code == C_E8P4 || oe.w2_code == C_S3K4) continue;
            if (!idle && vec[s].last_use + 1 >= cache_tick) continue;
            vic.push_back({exp_heat[o], static_cast<int>(s)});
        }
        const size_t n = std::min(vic.size(), kv.second.size());
        std::partial_sort(vic.begin(), vic.begin() + static_cast<std::ptrdiff_t>(n), vic.end());
        for (size_t k = 0; k < n; ++k) {
            const double hc = exp_heat[kv.second[k]], hv = vic[k].first;
            if (hc <= 1.2 * hv + 2.0 * heat_gain) break;  // a swap costs one slab copy: it must save more than that
            // an exchange needs the pinned slab of the candidate; without one only a backed victim can go
            if (!backed(vec[static_cast<size_t>(vic[k].second)].owner) &&
                (!exp_host[kv.second[k]] || spare_slabs[kv.first].size() < static_cast<size_t>(kPromoPin))) continue;
            out.push_back(Swap{kv.second[k], vic[k].second, kv.first, hc - hv});
        }
    }
    std::sort(out.begin(), out.end(), [](const Swap& a, const Swap& b) { return a.gain != b.gain ? a.gain > b.gain : a.cand < b.cand; });
    if (out.size() > max_n) out.resize(max_n);
}

sycl::event Engine::start_swap(const Swap& s, uint8_t* staged) {
    VramSlot& vs = vram_classes.at(s.cls_key)[static_cast<size_t>(s.slot_idx)];
    if (!vs.ptr || vs.owner < 0) return qc.ext_oneapi_submit_barrier();
    const int victim = vs.owner;
    exp_dev[victim] = nullptr;
    exp_slot_idx[victim] = -1;
    exp_miss_cnt[victim] = 0;
    vs.owner = -1;
    exp_in_promo[s.cand] = 1;
    moved[static_cast<size_t>(victim)] = moved[static_cast<size_t>(s.cand)] = 1;
    const size_t bb = is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(s.cand / 512)]) : static_cast<size_t>(ents[s.cand].body_bytes);
    uint8_t* out = nullptr;
    if (!backed(victim)) {
        auto& sp = spare_slabs.at(s.cls_key);
        out = sp.back();
        sp.pop_back();
        qc.memcpy(out, vs.ptr, static_cast<size_t>(ents[victim].body_bytes));  // qc is in-order: read out before the overwrite
    }
    sycl::event ev = qc.memcpy(vs.ptr, staged ? staged : exp_host[s.cand], bb);
    if (out) {
        exp_host[victim] = out;
        swapped_out.push_back({s.cls_key, exp_host[s.cand]});  // free once the copies are done (complete_active_promos)
        exp_host[s.cand] = nullptr;
    }
    active_promos.push_back(ActivePromo{s.cand, victim, s.cls_key, s.slot_idx, ev});
    return ev;
}

void Engine::verify_cache() {
    if (is_gguf || moved.empty()) return;
    complete_active_promos();
    q.wait();
    qc.wait();
    size_t n = 0, bad = 0, lost = 0;
    for (size_t i = 0; i < ents.size(); ++i) {
        if (!moved[i]) continue;
        ++n;
        const uint8_t* want = sec4 + ents[i].body_off;
        const size_t bb = ents[i].body_bytes;
        if (!exp_dev[i] && !backed(static_cast<int>(i))) ++lost;
        if (exp_host[i] && std::memcmp(exp_host[i], want, bb) != 0) ++bad;
        if (exp_dev[i]) {
            qc.memcpy(promo_pin[0], exp_dev[i], bb).wait();
            if (std::memcmp(promo_pin[0], want, bb) != 0) ++bad;
        }
    }
    std::fprintf(stderr, "[ncsy] [cache] verify: %zu moved experts, %zu wrong copies, %zu without a copy\n", n, bad, lost);
}

void Engine::bulk_exchange() {
    bulk_due = false;
    if (!adaptive_on() || promo_bulk <= 0) return;
    const double t0 = now_s();
    complete_active_promos();
    std::vector<int> cands;
    for (size_t i = 0; i < ents.size(); ++i) if (!exp_dev[i]) cands.push_back(static_cast<int>(i));
    std::vector<Swap> sw;
    pick_swaps(cands, static_cast<size_t>(promo_bulk), true, sw);
    if (sw.empty()) return;
    q.wait();
    qc.wait();
    auto direct = [&](int i) { return exp_host[i] != nullptr && (!is_gguf || exp_host_soa); };
    for (size_t b = 0; b < sw.size(); b += kPromoPin) {
        const int n = static_cast<int>(std::min<size_t>(kPromoPin, sw.size() - b));
        bool any = false;
        for (int k = 0; k < n; ++k) any = any || !direct(sw[b + static_cast<size_t>(k)].cand);
        if (any) {
            pool->run(n, [&](int k) {
                const int c = sw[b + static_cast<size_t>(k)].cand;
                if (direct(c)) return;
                if (is_gguf) gguf_stage_expert_host(c, promo_pin[k]);
                else std::memcpy(promo_pin[k], expert_host_ptr(c), ents[c].body_bytes);
            });
        }
        for (int k = 0; k < n; ++k) {
            const Swap& s = sw[b + static_cast<size_t>(k)];
            start_swap(s, direct(s.cand) ? nullptr : promo_pin[k]);
        }
        complete_active_promos();  // gives the spare slabs back for the next batch
    }
    n_bulk += static_cast<long>(sw.size());
    complete_active_promos();
    static const bool stats = std::getenv("NCSY_CACHE_STATS") != nullptr;
    if (stats) std::fprintf(stderr, "[ncsy] [cache] bulk exchange: %zu experts in %.0f ms\n", sw.size(), (now_s() - t0) * 1000.0);
}

void Engine::launch_pending_promos() {
    if (adaptive_on()) {
        if (miss_list.empty()) return;
        for (int c : miss_list) miss_seen[static_cast<size_t>(c)] = 0;
        std::vector<Swap> sw;
        // while a prompt borrows expert memory its slots are buffers, not experts
        if (active_promos.empty() && !pp_borrowed) pick_swaps(miss_list, static_cast<size_t>(promo_step), false, sw);
        miss_list.clear();
        for (size_t k = 0; k < sw.size(); ++k) {
            const int c = sw[k].cand;
            uint8_t* staged = nullptr;
            if (!exp_host[c] || (is_gguf && !exp_host_soa)) {
                staged = promo_pin[k];
                if (is_gguf) gguf_stage_expert_host(c, staged);
                else std::memcpy(staged, expert_host_ptr(c), ents[c].body_bytes);
            }
            start_swap(sw[k], staged);
        }
        return;
    }
    if (pending_promos.empty()) return;
    int pslot = 0;
    for (const PromoReq& req : pending_promos) {
        if (pslot >= 4 || exp_dev[req.cand] != nullptr) {
            exp_in_promo[req.cand] = 0;
            continue;
        }
        auto it = vram_classes.find(req.cls_key);
        if (it == vram_classes.end() || it->second.empty()) {
            exp_in_promo[req.cand] = 0;
            continue;
        }
        auto& vec = it->second;
        // Protect the hottest 75% prior-seeded head; only evict truly cold victims from the bottom 25% tail!
        const size_t tail_beg = fixed_slots(vec.size());
        const size_t tail_len = vec.size() - tail_beg;
        if (tail_len < 4) {
            exp_in_promo[req.cand] = 0;
            continue;
        }
        size_t& clk = vram_clock[req.cls_key];
        const size_t nscan = std::min<size_t>(16, tail_len);
        int best_idx = -1;
        double best_score = 1e30;
        for (size_t k = 0; k < nscan; ++k) {
            const size_t si = tail_beg + ((clk + k) % tail_len);
            const VramSlot& s = vec[si];
            if (!s.ptr || s.owner < 0) continue;  // trimmed or already in-flight
            if (s.last_use + 8 >= cache_tick) continue;  // used recently
            if (s.hits > 1) continue;  // actively hit in this session
            const double age = static_cast<double>(cache_tick - s.last_use);
            const double sc = static_cast<double>(s.hits) * 10.0 + static_cast<double>(prior[s.owner]) * 10000.0 - age * 0.05;
            if (sc < best_score) {
                best_score = sc;
                best_idx = static_cast<int>(si);
            }
        }
        clk = (clk + nscan) % tail_len;
        if (best_idx < 0) {
            exp_in_promo[req.cand] = 0;
            continue;
        }
        VramSlot& vs = vec[static_cast<size_t>(best_idx)];
        const int victim = vs.owner;
        exp_dev[victim] = nullptr;
        exp_slot_idx[victim] = -1;
        exp_miss_cnt[victim] = 0;
        vs.owner = -1;
        const size_t bb = is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(req.cand / 512)]) : static_cast<size_t>(ents[req.cand].body_bytes);
        const uint8_t* src = (is_gguf && !exp_host_soa) ? nullptr : exp_host[req.cand];
        if (!src) {
            // Stage (and for GGUF, transpose to SOA-16) into a reserved pinned slot for async PCIe DMA
            uint8_t* pbuf = pin[kScratch - 1 - pslot];
            if (is_gguf) gguf_stage_expert_host(req.cand, pbuf);
            else std::memcpy(pbuf, expert_host_ptr(req.cand), bb);
            src = pbuf;
        }
        sycl::event ev = qc.memcpy(vs.ptr, src, bb);
        active_promos.push_back(ActivePromo{req.cand, victim, req.cls_key, best_idx, ev});
        ++pslot;
    }
    pending_promos.clear();
}

void Engine::complete_active_promos() {
    if (active_promos.empty()) return;
    size_t ed_upd_n = 0;
    const size_t ed_upd_cap = static_cast<size_t>(2 * kPromoPin);
    for (auto& ap : active_promos) {
        ap.ev.wait();
        auto& vec = vram_classes.at(ap.cls_key);
        VramSlot& vs = vec[static_cast<size_t>(ap.slot_idx)];
        vs.owner = ap.cand;
        vs.last_use = cache_tick;
        vs.hits = 2;
        exp_dev[ap.cand] = vs.ptr;
        exp_slot_idx[ap.cand] = ap.slot_idx;
        exp_miss_cnt[ap.cand] = 0;
        exp_in_promo[ap.cand] = 0;
        ++n_promotions;
        if (async_ok && ed_d) {
            auto fill_ed = [&](int id) {
                const ExpertEntry& e = ents[id];
                const size_t sl = static_cast<size_t>(id / 512);
                ExpDev d{};
                d.ptr = exp_dev[id] ? exp_dev[id] : exp_host[id];
                d.w2_off = is_gguf ? layer_w2_off[sl] : e.w2_off;
                d.w1_code = static_cast<uint8_t>(is_gguf ? layer_w1_code[sl] : e.w1_code);
                d.w2_code = static_cast<uint8_t>(is_gguf ? layer_w2_code[sl] : e.w2_code);
                d.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
                d.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
                d.vram = exp_dev[id] ? 1 : 0;
                return d;
            };
            if (ed_upd_n + 2 > ed_upd_cap) {
                q.wait();
                ed_upd_n = 0;
            }
            ed_upd_h[ed_upd_n] = fill_ed(ap.victim);
            ed_upd_h[ed_upd_n + 1] = fill_ed(ap.cand);
            q.memcpy(ed_d + ap.victim, &ed_upd_h[ed_upd_n], sizeof(ExpDev));
            q.memcpy(ed_d + ap.cand, &ed_upd_h[ed_upd_n + 1], sizeof(ExpDev));
            ed_upd_n += 2;
        }
    }
    if (ed_upd_n > 0) q.wait();
    active_promos.clear();
    for (const auto& p : swapped_out) spare_slabs[p.first].push_back(p.second);
    swapped_out.clear();
}

void Engine::run_block(int bi, int Tn, int) {
    const int lid = lids[bi];
    const std::string pf = "layers." + std::to_string(lid) + ".";
    float* pre = cur;
    float* mid = pre;
    double t0;
    const bool has_attn = has(pf + "attention_norm.weight");
    const bool has_ffn = has(pf + "ffn_norm.weight");
    const bool has_moe = has_ffn && !has(pf + "ffn.ffn.w1.weight");
    const bool do_early_moe = (Tn >= 1 && Tn <= 8 && has_attn && has_moe && uniform_flags && !async_ok && cpu_moe_on && !(g_abl & 32));
    static const bool simple_moe = std::getenv("NCSY_SIMPLE_MOE") != nullptr;
    const bool do_early_pf = (Tn > 8 && has_attn && has_moe && !simple_moe);

    if (do_early_moe) {
        // ShortcutMoE reads `pre` (pre-mixer state): route early BEFORE mixer runs on GPU (zero q.wait()!).
        float sa[3];
        for (int s = 0; s < 3; ++s) sa[s] = hc_read(pf + "shortcut_moe_reader.read_logit", s);
        wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xsc, Tn, D, 1e-5f);
        moe_early_start(lid, Tn);
    } else if (do_early_pf) {
        // Prefill early ShortcutMoE routing: compute gate + route + down_proj + async idx_h D2H BEFORE mixer overwrites xa!
        const double tr0 = now_s();
        float sa[3];
        for (int s = 0; s < 3; ++s) sa[s] = hc_read(pf + "shortcut_moe_reader.read_logit", s);
        wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xa, Tn, D, 1e-5f);
        route_moe(pf, xa, Tn);
        { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
        ev_pf_route = q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t));
        pf_early_active = true;
        tick("moe_route", tr0);
    }

    if (has_attn) {
        float a[3], w[3], g[3];
        coeffs(*this, pf + "attention_connection.reader.read_logit", pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit", a, w, g);
        t0 = now_s();
        if (!(Tn == 1 && (g_abl & 32))) wide_read_rms(q, pre, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "attention_norm.weight").dev), xa, Tn, D, 1e-5f);
        if (is_gdp_layer(lid)) { gdp_layer(lid, Tn); tick("gdp", t0); }
        else { dsa_layer(lid, Tn); tick("dsa", t0); }
        if (!(Tn == 1 && (g_abl & 32))) wide_write(q, pre, um, st_m, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
        mid = st_m;
    }
    if (has_ffn) {
        float a[3], w[3], g[3];
        coeffs(*this, pf + "ffn_connection.reader.read_logit", pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", a, w, g);
        t0 = now_s();
        if (!(Tn == 1 && (g_abl & 32))) wide_read_rms(q, mid, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "ffn_norm.weight").dev), xb, Tn, D, 1e-5f);
        if (!has_moe) {
            dense_ffn(lid, Tn);
            tick("dense", t0);
        } else if (do_early_moe) {
            moe_early_finish(lid, Tn);
        } else if (do_early_pf) {
            moe_layer(lid, Tn);
        } else {
            float sa[3], sw[3], sg[3];
            for (int s = 0; s < 3; ++s) sa[s] = hc_read(pf + "shortcut_moe_reader.read_logit", s);
            (void)sw; (void)sg;
            if (!(Tn == 1 && (g_abl & 32))) wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xa, Tn, D, 1e-5f);
            moe_layer(lid, Tn);
        }
        if (mid == cur) {  // dense-only block: write into the other buffer
            if (!(Tn == 1 && (g_abl & 32))) wide_write(q, mid, uf, alt, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
            std::swap(cur, alt);
        } else {  // `pre` (= cur) is no longer needed once the shortcut reader ran
            if (!(Tn == 1 && (g_abl & 32))) wide_write(q, mid, uf, cur, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
        }
    } else {
        // M-only block: the new state is `mid`
        if (mid == st_m) std::swap(cur, st_m);
    }
}

static void trace_state(Engine& E, int lid, int Tn, const char* what) {
    std::vector<float> h(static_cast<size_t>(Tn) * 3 * E.D);
    E.q.memcpy(h.data(), E.cur, h.size() * 4).wait();
    double s = 0;
    for (float v : h) s += std::fabs(v);
    const float* last = h.data() + static_cast<size_t>(Tn - 1) * 3 * E.D;
    std::fprintf(stderr, "TRACE %s lid=%d meanabs=%.6f last_s0=[%.5f %.5f %.5f %.5f] last_s1=[%.5f %.5f]\n", what, lid, s / h.size(), last[0], last[1], last[2], last[3], last[E.D], last[E.D + 1]);
}

void Engine::gather_embed(const int32_t* ids, int n, float* dst_emb) {
    const Tensor& te = T("tok_embeddings.weight");
    if (te.dev) {
        q.memcpy(ids_d, ids, static_cast<size_t>(n) * 4);
        embed_rows(q, te.code, te.dev, ids_d, dst_emb, n, D, e8p);
    } else {
        for (int i = 0; i < n; ++i) {
            std::memcpy(emb_raw_h + static_cast<size_t>(i) * emb_row_bytes,
                        te.host + static_cast<size_t>(ids[i]) * emb_row_bytes, emb_row_bytes);
        }
        q.memcpy(emb_raw_d, emb_raw_h, static_cast<size_t>(n) * emb_row_bytes);
        embed_rows(q, te.code, emb_raw_d, nullptr, dst_emb, n, D, e8p);
    }
    if (te.fwht) fwht128(q, dst_emb, static_cast<size_t>(n) * (D / 128));
    if (img_rows && img_next < img_total) {
        // Splice Pixtral image embeddings over the [IMG] (token 10) placeholder rows, in order.
        // Runs after the FWHT above: encoder rows are plain embeddings, not FWHT-coded.
        // Copies are issued per contiguous run from the persistent img_stage buffer, then the
        // queue is waited on: async memcpy sources must stay alive until the copies complete
        // (a stack/heap temporary freed at return faults on the copy engine).
        size_t i = 0;
        while (i < static_cast<size_t>(n) && img_next < img_total) {
            if (ids[i] != 10) { ++i; continue; }
            const size_t run_start = i;
            const size_t row0 = img_next;
            while (i < static_cast<size_t>(n) && ids[i] == 10 && img_next < img_total) { ++i; ++img_next; }
            const size_t run = i - run_start;
            img_stage.resize(run * static_cast<size_t>(D));
            for (size_t r = 0; r < run; ++r) {
                const uint16_t* row = img_rows + (row0 + r) * static_cast<size_t>(D);
                float* dst = img_stage.data() + r * static_cast<size_t>(D);
                for (int j = 0; j < D; ++j) dst[j] = bf16f(row[j]);
            }
            q.memcpy(dst_emb + run_start * static_cast<size_t>(D), img_stage.data(), run * static_cast<size_t>(D) * sizeof(float));
        }
        q.wait();
    }
}

void Engine::run_block_pre_dsa(int bi, int Tn) {
    const int lid = lids[bi];
    const std::string pf = "layers." + std::to_string(lid) + ".";
    float a[3], w[3], g[3];
    coeffs(*this, pf + "attention_connection.reader.read_logit", pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit", a, w, g);
    wide_read_rms(q, cur, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "attention_norm.weight").dev), xa, Tn, D, 1e-5f);
}

void Engine::run_block_post_dsa(int bi, int Tn) {
    const int lid = lids[bi];
    const std::string pf = "layers." + std::to_string(lid) + ".";
    float* pre = cur;
    float a[3], w[3], g[3];
    coeffs(*this, pf + "attention_connection.reader.read_logit", pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit", a, w, g);
    wide_write(q, pre, um, st_m, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
    float* mid = st_m;
    const bool has_ffn = has(pf + "ffn_norm.weight");
    const bool has_moe = has_ffn && !has(pf + "ffn.ffn.w1.weight");
    if (has_ffn) {
        coeffs(*this, pf + "ffn_connection.reader.read_logit", pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", a, w, g);
        wide_read_rms(q, mid, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "ffn_norm.weight").dev), xb, Tn, D, 1e-5f);
        if (!has_moe) {
            dense_ffn(lid, Tn);
        } else {
            float sa[3];
            for (int s = 0; s < 3; ++s) sa[s] = hc_read(pf + "shortcut_moe_reader.read_logit", s);
            wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xa, Tn, D, 1e-5f);
            moe_layer(lid, Tn);
        }
        wide_write(q, mid, uf, cur, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
    } else {
        if (mid == st_m) std::swap(cur, st_m);
    }
}

void Engine::run_readout_logits(int n, int nlog) {
    float a[3];
    for (int s = 0; s < 3; ++s) a[s] = hc_read("wide_residual_readout.read_logit", s);
    const int r0 = n - nlog;
    if (mtp.loaded && hfin_raw) {
        wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin_raw, nlog, D, 1e-5f);
        q.memcpy(hfin, hfin_raw, static_cast<size_t>(nlog) * D * 4);
    } else {
        wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin, nlog, D, 1e-5f);
    }
    const Tensor& to = T("output.weight");
    if (to.fwht) fwht128(q, hfin, static_cast<size_t>(nlog) * (D / 128));
    mm(to.code, to.dev, to.rows, to.cols, hfin, logits, nlog);
}

bool Engine::prefill_chunk_graphed(const int32_t* ids, int n) {
    const bool rec = record_hist && mtp.loaded && n <= MtpState::HIST_SLOTS;
    const int sidx = (n - 1) * 2 + (rec ? 1 : 0);
    auto& sl = tgraphs->slots[sidx];

    // Upload tiny input rows BEFORE graph replay (the graph decodes from emb_raw_d / ids_d)
    const Tensor& te = T("tok_embeddings.weight");
    if (te.dev) {
        q.memcpy(ids_d, ids, static_cast<size_t>(n) * 4);
    } else {
        for (int i = 0; i < n; ++i) {
            std::memcpy(emb_raw_h + static_cast<size_t>(i) * emb_row_bytes,
                        te.host + static_cast<size_t>(ids[i]) * emb_row_bytes, emb_row_bytes);
        }
        q.memcpy(emb_raw_d, emb_raw_h, static_cast<size_t>(n) * emb_row_bytes);
    }

    if (!sl.captured) {
        sl.dsa_bi.clear();
        for (size_t bi = 0; bi < lids.size(); ++bi) {
            const std::string pf = "layers." + std::to_string(lids[bi]) + ".";
            if (has(pf + "attention_norm.weight") && !is_gdp_layer(lids[bi])) {
                sl.dsa_bi.push_back(static_cast<int>(bi));
            }
        }
        const size_t nseg = sl.dsa_bi.size() + 1;
        sl.segs.clear();
        sl.segs.reserve(nseg);
        try {
            q.wait();
            for (size_t s = 0; s < nseg; ++s) {
                sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
                g.begin_recording(q);
                if (s == 0) {
                    if (te.dev) embed_rows(q, te.code, te.dev, ids_d, emb, n, D, e8p);
                    else embed_rows(q, te.code, emb_raw_d, nullptr, emb, n, D, e8p);
                    if (te.fwht) fwht128(q, emb, static_cast<size_t>(n) * (D / 128));
                    spread3(q, emb, cur, n, D);
                    const int bi_end = sl.dsa_bi.empty() ? static_cast<int>(lids.size()) : sl.dsa_bi[0];
                    for (int bi = 0; bi < bi_end; ++bi) run_block(bi, n, past);
                    if (!sl.dsa_bi.empty()) run_block_pre_dsa(sl.dsa_bi[0], n);
                } else {
                    const int prev_bi = sl.dsa_bi[s - 1];
                    run_block_post_dsa(prev_bi, n);
                    const int bi_end = (s < sl.dsa_bi.size()) ? sl.dsa_bi[s] : static_cast<int>(lids.size());
                    for (int bi = prev_bi + 1; bi < bi_end; ++bi) run_block(bi, n, past);
                    if (s < sl.dsa_bi.size()) run_block_pre_dsa(sl.dsa_bi[s], n);
                }
                if (s + 1 == nseg) run_readout_logits(n, n);
                g.end_recording();
                sl.segs.push_back(g.finalize());
                if (s + 1 == nseg) launch_pending_promos();
                q.ext_oneapi_graph(sl.segs.back());
                if (s < sl.dsa_bi.size()) dsa_layer(lids[sl.dsa_bi[s]], n);
            }
            sl.end_cur = cur;
            sl.end_alt = alt;
            sl.end_stm = st_m;
            sl.captured = true;
            past += n;
            if (kv_stream_on && past > kv_stream_high) kv_stream_high = past;
            return true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[ncsy] trunk graph capture unavailable (%s); falling back to eager\n", ex.what());
            sl.segs.clear();
            trunk_graph_on = false;
            return false;
        }
    }

    const size_t nseg = sl.segs.size();
    for (size_t s = 0; s < nseg; ++s) {
        if (s + 1 == nseg) launch_pending_promos();
        q.ext_oneapi_graph(sl.segs[s]);
        if (s < sl.dsa_bi.size()) dsa_layer(lids[sl.dsa_bi[s]], n);
    }
    cur = sl.end_cur;
    alt = sl.end_alt;
    st_m = sl.end_stm;
    past += n;
    if (kv_stream_on && past > kv_stream_high) kv_stream_high = past;
    return true;
}

void Engine::prefill_chunk(const int32_t* ids, int n, bool want_logits, int nlog) {
    complete_active_promos();
    if (n > 8) bulk_due = true;
    else if (bulk_due && !pp_borrowed) bulk_exchange();
    heat_advance(n);
    if (kv_stream_on && past < kv_stream_high) kv_stream_rewind(past);
    if (!kv_ensure_capacity(past + n)) {
        throw std::runtime_error("KV capacity growth failed (need " + std::to_string(past + n) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
    }
    ++cache_tick;
    cur = st_a;
    alt = st_b;
    st_m = st_m_base;
    static const bool trace = std::getenv("NCSY_TRACE") != nullptr;
    if (async_ok && trunk_graph_on && !o.prof && !trace && !all_cb && !g_abl && img_next >= img_total && want_logits && nlog == n && n >= 1 && n <= 8) {
        if (prefill_chunk_graphed(ids, n)) return;
        cur = st_a;
        alt = st_b;
        st_m = st_m_base;
    }
    gather_embed(ids, n, emb);
    spread3(q, emb, cur, n, D);
    if (trace) trace_state(*this, -1, n, "embed");
    for (size_t bi = 0; bi < lids.size(); ++bi) {
        run_block(static_cast<int>(bi), n, past);
        if (trace) trace_state(*this, lids[bi], n, "block");
    }
    past += n;
    if (!slots.empty()) slots[static_cast<size_t>(bound_slot)].past = past;
    if (kv_stream_on && past > kv_stream_high) kv_stream_high = past;
    if (n <= 8) launch_pending_promos();  // async PCIe promotions overlap completely with lm_head!
    if (all_cb) {
        // logits of every position of this chunk, 32 rows at a time (golden / KL runs)
        float a[3];
        for (int s = 0; s < 3; ++s) a[s] = hc_read("wide_residual_readout.read_logit", s);
        const Tensor& to = T("output.weight");
        std::vector<float> host(static_cast<size_t>(32) * V);
        for (int r0 = 0; r0 < n; r0 += 32) {
            const int nr = std::min(32, n - r0);
            wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin, nr, D, 1e-5f);
            if (to.fwht) fwht128(q, hfin, static_cast<size_t>(nr) * (D / 128));
            mm(to.code, to.dev, to.rows, to.cols, hfin, logits, nr);
            q.memcpy(host.data(), logits, static_cast<size_t>(nr) * V * 4).wait();
            all_cb(host.data(), past - n + r0, nr);
        }
        return;
    }
    if (want_logits) {
        const double t0 = now_s();
        run_readout_logits(n, nlog);
        tick("lm_head", t0);
    }
}

void Engine::forward_prompt_mtp(const int32_t* ids, int n) {
    if (!mtp.loaded) { forward(ids, n, nullptr, 1); return; }
    if (!kv_ensure_capacity(past + n)) {
        throw std::runtime_error("KV capacity growth failed (need " + std::to_string(past + n) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
    }
    mtp.reset_ring(0);
    const bool borrowed = pp_borrow_begin(n);
    const int first_cell = std::max(0, (n - 1) - mtp.W_mtp);
    float a[3];
    for (int s = 0; s < 3; ++s) a[s] = hc_read("wide_residual_readout.read_logit", s);
    bool have_prev = false;
    int done = 0;
    while (done < n) {
        const int c = std::min(CH, n - done);
        const bool last = (done + c == n);
        prefill_chunk(ids + done, c, last, last ? 1 : 0);
        if (done + c > first_cell || last) {
            wide_read_rms(q, cur, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin_raw, c, D, 1e-5f);
            mtp_prefill_tail(*this, ids, n, hfin_raw, done, c, have_prev);
        }
        done += c;
    }
    mtp_begin_request(*this, ids, n);
    if (borrowed) pp_borrow_end();
    else q.wait();
}

void Engine::forward_stage0(const int32_t* ids, int n, float* host_cur_out) {
    complete_active_promos();
    if (kv_stream_on && past < kv_stream_high) kv_stream_rewind(past);
    if (!kv_ensure_capacity(past + n)) {
        throw std::runtime_error("KV capacity growth failed (need " + std::to_string(past + n) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
    }
    cur = st_a;
    alt = st_b;
    st_m = st_m_base;
    gather_embed(ids, n, emb);
    spread3(q, emb, cur, n, D);
    const int end_bi = (layer_end < 0) ? static_cast<int>(lids.size()) : std::min(layer_end, static_cast<int>(lids.size()));
    for (int bi = layer_begin; bi < end_bi; ++bi) {
        run_block(bi, n, past);
    }
    past += n;
    if (!slots.empty()) slots[static_cast<size_t>(bound_slot)].past = past;
    if (kv_stream_on && past > kv_stream_high) kv_stream_high = past;
    q.memcpy(host_cur_out, cur, static_cast<size_t>(n) * 3 * D * sizeof(float)).wait();
}

void Engine::forward_stage1(const float* host_cur_in, int n, std::vector<float>* out, int nlog, bool want_logits) {
    complete_active_promos();
    if (kv_stream_on && past < kv_stream_high) kv_stream_rewind(past);
    if (!kv_ensure_capacity(past + n)) {
        throw std::runtime_error("KV capacity growth failed (need " + std::to_string(past + n) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
    }
    cur = st_a;
    alt = st_b;
    st_m = st_m_base;
    q.memcpy(cur, host_cur_in, static_cast<size_t>(n) * 3 * D * sizeof(float));
    const int end_bi = (layer_end < 0) ? static_cast<int>(lids.size()) : std::min(layer_end, static_cast<int>(lids.size()));
    for (int bi = layer_begin; bi < end_bi; ++bi) {
        run_block(bi, n, past);
    }
    past += n;
    if (!slots.empty()) slots[static_cast<size_t>(bound_slot)].past = past;
    if (kv_stream_on && past > kv_stream_high) kv_stream_high = past;
    if (n <= 8) launch_pending_promos();
    if (want_logits) {
        run_readout_logits(n, std::min(nlog, std::min(n, 64)));
    }
    if (out) {
        out->resize(static_cast<size_t>(std::min(nlog, 64)) * V);
        q.memcpy(out->data(), logits, out->size() * 4).wait();
    } else if (n > 8) {
        q.wait();
    }
}

void Engine::forward_multi(const int* slot_ids, const int32_t* ids, int B) {
    if (B <= 0) return;
    complete_active_promos();
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        const int need = slots[static_cast<size_t>(s)].past + 1;
        if (!kv_ensure_slot_capacity(s, need)) {
            throw std::runtime_error("KV capacity growth failed for slot " + std::to_string(s) +
                                     " (need " + std::to_string(need) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
        }
    }
    struct Guard {
        Engine& e;
        ~Guard() { e.multi_slots = nullptr; e.multi_B = 0; }
    } guard{*this};
    multi_slots = slot_ids;
    multi_B = B;
    ++cache_tick;
    cur = st_a;
    alt = st_b;
    st_m = st_m_base;
    gather_embed(ids, B, emb);
    spread3(q, emb, cur, B, D);
    for (size_t bi = 0; bi < lids.size(); ++bi) {
        run_block(static_cast<int>(bi), B, 0);
    }
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        slots[static_cast<size_t>(s)].past += 1;
        if (s == bound_slot) past = slots[static_cast<size_t>(s)].past;
    }
    launch_pending_promos();
    run_readout_logits(B, B);
}

void Engine::forward_stage0_multi(const int* slot_ids, const int32_t* ids, int B, float* host_cur_out) {
    if (B <= 0) return;
    complete_active_promos();
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        const int need = slots[static_cast<size_t>(s)].past + 1;
        if (!kv_ensure_slot_capacity(s, need)) {
            throw std::runtime_error("KV capacity growth failed for slot " + std::to_string(s) +
                                     " (need " + std::to_string(need) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
        }
    }
    struct Guard {
        Engine& e;
        ~Guard() { e.multi_slots = nullptr; e.multi_B = 0; }
    } guard{*this};
    multi_slots = slot_ids;
    multi_B = B;
    ++cache_tick;
    cur = st_a;
    alt = st_b;
    st_m = st_m_base;
    gather_embed(ids, B, emb);
    spread3(q, emb, cur, B, D);
    const int end_bi = (layer_end < 0) ? static_cast<int>(lids.size()) : std::min(layer_end, static_cast<int>(lids.size()));
    for (int bi = layer_begin; bi < end_bi; ++bi) {
        run_block(bi, B, 0);
    }
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        slots[static_cast<size_t>(s)].past += 1;
        if (s == bound_slot) past = slots[static_cast<size_t>(s)].past;
    }
    q.memcpy(host_cur_out, cur, static_cast<size_t>(B) * 3 * D * sizeof(float)).wait();
}

void Engine::forward_stage1_multi(const int* slot_ids, const float* host_cur_in, int B) {
    if (B <= 0) return;
    complete_active_promos();
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        const int need = slots[static_cast<size_t>(s)].past + 1;
        if (!kv_ensure_slot_capacity(s, need)) {
            throw std::runtime_error("KV capacity growth failed for slot " + std::to_string(s) +
                                     " (need " + std::to_string(need) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
        }
    }
    struct Guard {
        Engine& e;
        ~Guard() { e.multi_slots = nullptr; e.multi_B = 0; }
    } guard{*this};
    multi_slots = slot_ids;
    multi_B = B;
    ++cache_tick;
    cur = st_a;
    alt = st_b;
    st_m = st_m_base;
    q.memcpy(cur, host_cur_in, static_cast<size_t>(B) * 3 * D * sizeof(float));
    const int end_bi = (layer_end < 0) ? static_cast<int>(lids.size()) : std::min(layer_end, static_cast<int>(lids.size()));
    for (int bi = layer_begin; bi < end_bi; ++bi) {
        run_block(bi, B, 0);
    }
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        slots[static_cast<size_t>(s)].past += 1;
        if (s == bound_slot) past = slots[static_cast<size_t>(s)].past;
    }
    launch_pending_promos();
    run_readout_logits(B, B);
}

void Engine::forward(const int32_t* ids, int n, std::vector<float>* out, int nlog) {
    if (!kv_ensure_capacity(past + n)) {
        throw std::runtime_error("KV capacity growth failed (need " + std::to_string(past + n) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
    }
    const bool borrowed = (n >= 2048 && !all_cb) ? pp_borrow_begin(n) : false;
    int done = 0;
    while (done < n) {
        const int c = std::min(CH, n - done);
        const bool last = (done + c == n);
        prefill_chunk(ids + done, c, last, last ? std::min(nlog, std::min(c, 64)) : 0);
        done += c;
    }
    if (borrowed) pp_borrow_end();
    if (out) {
        out->resize(static_cast<size_t>(std::min(nlog, 64)) * V);
        q.memcpy(out->data(), logits, out->size() * 4).wait();
    } else if (n > 8) q.wait();  // prefill chunks wait for honest PP timing; decode & verify T=1..8 immediately follow with argmax_rows + pinned readback!
}

// expert hit / lookup counters of the no-sync decode path (device side) into n_hit / n_miss
void Engine::fold_counters() {
    if (!async_ok) return;
    unsigned long long c[2] = {0, 0};
    q.memcpy(c, cnt_d, 16).wait();
    if (c[1] == 0) return;
    q.memset(cnt_d, 0, 16).wait();
    n_hit += static_cast<long>(c[0]);
    n_miss += static_cast<long>(c[1] - c[0]);
    n_ram_hit += static_cast<long>(c[1] - c[0]);
}

int32_t Engine::next_token_greedy() {
    // argmax of the last logits row into pinned host memory (avoids pageable staging overhead)
    argmax_rows(q, logits, V, am_d, 1);
    q.memcpy(am_h, am_d, 4).wait();
    return am_h[0];
}

}  // namespace ncsy
