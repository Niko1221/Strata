// ncsy_engine.cpp - see ncsy_engine.hpp
#include "ncsy_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../../ncx/ncx_pack.hpp"

namespace ncsy {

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

void Engine::load(const Opts& op) {
    o = op;
    CH = o.chunk;
    if (!mf.open(o.pack)) throw std::runtime_error("cannot open pack " + o.pack);
    if (std::memcmp(mf.p, "STRATA\0\1", 8) != 0) throw std::runtime_error("not a .strata pack");
    for (int i = 0; i < 6; ++i) {
        std::memcpy(&sec[i][0], mf.p + 0x20 + 64 * i, 8);
        std::memcpy(&sec[i][1], mf.p + 0x20 + 64 * i + 8, 8);
    }
    // index: from the pack's own manifest (Section 0), or from a flat text index (dev: make_idx.py) when --idx is given
    if (o.idx.empty()) {
        ncx::Pack pk;
        std::string err;
        if (!pk.open(o.pack, err)) throw std::runtime_error("pack: " + err);
        lids = pk.layer_ids;
        moe_lids = pk.moe_ids;
        for (auto& pt : pk.tensors) {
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
        prior.resize(pk.experts.size());
        for (size_t i = 0; i < pk.experts.size(); ++i) prior[i] = pk.experts[i].p_hit;
        manifest_text = pk.manifest_text;
        pk.close();
    } else {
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
    sec4 = mf.p + sec[4][0];
    if (sec[3][1] >= 14336 * 32) {
        ents.resize(14336);
        std::memcpy(ents.data(), mf.p + sec[3][0], 14336 * 32);
    }
    if (prior.size() != ents.size()) {  // dev idx path (or no manifest prior): the Section 2 strp_prior_f32 at the start of the section
        prior.assign(ents.size(), 0.f);
        if (sec[2][1] >= ents.size() * 4) std::memcpy(prior.data(), mf.p + sec[2][0], ents.size() * 4);
    }
    // upload the trunk (everything except what the host reads itself) into one device arena
    const double t0 = now_s();
    // S8_K trunk matrices are repacked while they are uploaded (int8 [N][K] + fp16 group scales: 16-byte aligned loads in the decode GEMV)
    if (!std::getenv("NCSY_NO_S8R")) {
        for (auto& kv : tens) {
            Tensor& t = kv.second;
            if (t.code == C_S8K && kv.first != "tok_embeddings.weight" && t.rows > 0 && t.cols % 256 == 0) {
                t.repack = true;
                t.code = C_S8R;
                t.bytes = mat_bytes(C_S8R, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
            }
        }
    }
    size_t total = 0;
    for (auto& kv : tens) if (kv.second.code != 21 || kv.first == "sq.e8p_tables") total += (kv.second.bytes + 255) & ~size_t(255);
    uint8_t* arena = dalloc<uint8_t>(total);
    trunk_bytes = total;
    size_t cur_off = 0;
    for (auto& kv : tens) {
        Tensor& t = kv.second;
        if (t.code == 21 && kv.first != "sq.e8p_tables") continue;
        t.dev = arena + cur_off;
        cur_off += (t.bytes + 255) & ~size_t(255);
        std::vector<uint8_t> tmp;
        const uint8_t* srcp = t.host;
        if (t.repack) {
            tmp.resize(t.bytes);
            repack_s8k(t.host, t.rows, t.cols, tmp.data());
            srcp = tmp.data();
        }
        // copy in <=256 MiB pieces
        for (uint64_t c = 0; c < t.bytes; c += (256u << 20)) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(256u << 20, t.bytes - c));
            q.memcpy(t.dev + c, srcp + c, n);
        }
        q.wait();
    }
    e8p = tens.at("sq.e8p_tables").dev;
    std::fprintf(stderr, "[ncsy] trunk %.2f GiB uploaded in %.1fs (%zu tensors)\n", total / 1073741824.0, now_s() - t0, tens.size());

    alloc_state();

    // expert pool
    exp_dev.assign(28 * 512, nullptr);
    size_t maxbody = 0;
    for (auto& e : ents) maxbody = std::max<size_t>(maxbody, e.body_bytes);
    scratch_bytes = maxbody;
    for (int i = 0; i < kScratch; ++i) scratch[i] = dalloc<uint8_t>(scratch_bytes);
    for (int i = 0; i < kScratch; ++i) pin[i] = static_cast<uint8_t*>(sycl::malloc_host(scratch_bytes, q));
    tiles_cap = 2 * (static_cast<size_t>(CH) * 10 / 8 + 1100);
    tiles_d = dalloc<Tile>(tiles_cap);
    tiles_h = static_cast<Tile*>(sycl::malloc_host(tiles_cap * sizeof(Tile), q));
    y1 = dalloc<float>(static_cast<size_t>(CH) * 10 * 4096);
    xall = dalloc<float>(static_cast<size_t>(CH) * 10 * 768);
    xh = dalloc<sycl::half>(static_cast<size_t>(CH + 64) * 12288);
    xall_h = dalloc<sycl::half>(static_cast<size_t>(CH) * 10 * 768 + 64 * 768);
    y1_h = dalloc<sycl::half>(static_cast<size_t>(CH) * 10 * 4096 + 64 * 4096);
    no_xmx = std::getenv("NCSY_NO_XMX") != nullptr;
    i8pf = std::getenv("NCSY_NO_I8PF") == nullptr;  // int8 XMX prefill is the default; NCSY_NO_I8PF=1 selects the fp16 XMX path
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
    rf1_d = dalloc<uint8_t>(static_cast<size_t>(CH) * 10);
    rf2_d = dalloc<uint8_t>(static_cast<size_t>(CH) * 10);
    pool = new Pool(std::max(2u, std::min(12u, std::thread::hardware_concurrency() / 2)));
    items_d = dalloc<MultiItem>(20);
    items_h = static_cast<MultiItem*>(sycl::malloc_host(20 * sizeof(MultiItem), q));
    xin10 = dalloc<float>(10 * 768);
    h10 = dalloc<float>(10 * 4096);
    {
        size_t bad_al = 0;
        for (auto& e : ents) if (e.w2_off % 8) ++bad_al;
        g_multi_lc = bad_al == 0 && !std::getenv("NCSY_OLD_MULTI");
        std::fprintf(stderr, "[ncsy] lane-contiguous expert GEMV: %s (slabs with w2_off %% 8 != 0: %zu)\n", g_multi_lc ? "on" : "off", bad_al);
    }
    uniform_flags = !ents.empty();
    for (auto& e : ents) if (e.flags != 3) uniform_flags = false;
    std::fprintf(stderr, "[ncsy] expert flags uniform (FWHT on w1 and w2): %d\n", uniform_flags ? 1 : 0);
    double fg = free_gib();
    double budget = fg > 0 ? fg - o.reserve_gib : 20.0;
    if (o.pool_gib >= 0) budget = std::min(budget, o.pool_gib);
    if (o.vram_gib > 0) budget = std::min(budget, o.vram_gib - tracked_bytes / 1073741824.0);
    std::fprintf(stderr, "[ncsy] VRAM free %.2f GiB after trunk+state+buffers (tracked %.2f GiB); expert pool budget %.2f GiB\n", fg, tracked_bytes / 1073741824.0, budget);
    if (!ents.empty() && budget > 0.1) {
        std::vector<int> order(ents.size());
        std::iota(order.begin(), order.end(), 0);
        // residency prior: Section 2 strp_prior_f32 [28][512] at the start of the section (Section 3 aux0/aux1 are the w1/w2 byte lengths)
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prior[a] > prior[b]; });
        const size_t chunk_sz = 1u << 30;
        uint8_t* cur_chunk = nullptr;
        size_t used = 0, cap = 0;
        const size_t bud = static_cast<size_t>(budget * 1073741824.0);
        for (int i : order) {
            const size_t bb = ents[i].body_bytes;
            if (pool_bytes + bb > bud) continue;
            if (!cur_chunk || used + bb > cap) {
                cap = std::max(chunk_sz, bb);
                try { cur_chunk = dalloc<uint8_t>(cap); } catch (...) { break; }
                used = 0;
            }
            exp_dev[i] = cur_chunk + used;
            used += (bb + 15) & ~static_cast<size_t>(15);  // 16-byte aligned slabs (vector loads in the expert GEMV)
            pool_bytes += bb;
            q.memcpy(exp_dev[i], sec4 + ents[i].body_off, bb);
            ++n_resident;
            if ((n_resident & 255) == 0) q.wait();
        }
        q.wait();
    }
    std::fprintf(stderr, "[ncsy] experts resident %d / %zu (%.2f GiB), load done %.1fs\n", n_resident, ents.size(), pool_bytes / 1073741824.0, now_s() - t0);
    // RAM tier: the non-resident experts, hottest first, in pinned host memory (copied to VRAM straight from there on a miss)
    exp_host.assign(ents.size(), nullptr);
    if (!ents.empty()) {
        double ram_budget = o.ram_gib;
        if (ram_budget < 0) {
#ifdef _WIN32
            K32EmptyWorkingSet(GetCurrentProcess());  // the mapped pack pages touched so far go back to the standby list (still cached, counted as available)
            MEMORYSTATUSEX ms;
            ms.dwLength = sizeof(ms);
            GlobalMemoryStatusEx(&ms);
            ram_budget = static_cast<double>(ms.ullAvailPhys) / 1073741824.0 - 8.0;
            std::fprintf(stderr, "[ncsy] available RAM %.2f GiB of %.2f GiB\n", ms.ullAvailPhys / 1073741824.0, ms.ullTotalPhys / 1073741824.0);
#else
            ram_budget = 8.0;
#endif
        }
        std::fprintf(stderr, "[ncsy] RAM tier budget %.2f GiB\n", ram_budget);
        if (ram_budget > 0.1) {
            std::vector<int> order;
            for (size_t i = 0; i < ents.size(); ++i) if (!exp_dev[i]) order.push_back(static_cast<int>(i));
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prior[a] > prior[b]; });
            const size_t bud = static_cast<size_t>(ram_budget * 1073741824.0);
            const size_t chunk_sz = 256u << 20;
            uint8_t* cur = nullptr;
            size_t used = 0, cap = 0;
            std::vector<std::pair<uint8_t*, int>> todo;
            for (int i : order) {
                const size_t bb = ents[i].body_bytes;
                if (ram_bytes + bb > bud) continue;
                if (!cur || used + bb > cap) {
                    cap = std::max(chunk_sz, bb);
                    cur = static_cast<uint8_t*>(sycl::malloc_host(cap, q));
                    if (!cur) break;
                    used = 0;
                }
                exp_host[i] = cur + used;
                used += (bb + 15) & ~static_cast<size_t>(15);  // 16-byte aligned slabs (vector loads in the expert GEMV)
                ram_bytes += bb;
                todo.push_back({exp_host[i], i});
            }
            pool->run(static_cast<int>(todo.size()), [&](int k) { std::memcpy(todo[k].first, sec4 + ents[todo[k].second].body_off, ents[todo[k].second].body_bytes); });
            n_ram = static_cast<int>(todo.size());
        }
    }
    std::fprintf(stderr, "[ncsy] RAM tier: %d experts (%.2f GiB pinned), total load %.1fs\n", n_ram, ram_bytes / 1073741824.0, now_s() - t0);
    // no-sync decode: possible when every expert is in VRAM or in pinned host RAM (kernels read the pinned slabs over PCIe)
    async_ok = uniform_flags && !ents.empty() && !std::getenv("NCSY_NO_ASYNC");
    for (size_t i = 0; async_ok && i < ents.size(); ++i) if (!exp_dev[i] && !exp_host[i]) async_ok = false;
    if (async_ok) {
        std::vector<ExpDev> h(ents.size());
        for (size_t i = 0; i < ents.size(); ++i) {
            const ExpertEntry& e = ents[i];
            ExpDev d{};
            d.ptr = exp_dev[i] ? exp_dev[i] : exp_host[i];
            static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
            if ((abl & 8) && !exp_dev[i]) d.ptr = scratch[0];  // timing experiment only (wrong output): the pinned-RAM experts read from VRAM instead of over PCIe
            d.w2_off = e.w2_off;
            d.w1_code = e.w1_code;
            d.w2_code = e.w2_code;
            d.rot1 = ((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0;
            d.rot2 = ((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0;
            d.vram = exp_dev[i] ? 1 : 0;
            h[i] = d;
        }
        ed_d = dalloc<ExpDev>(h.size());
        q.memcpy(ed_d, h.data(), h.size() * sizeof(ExpDev)).wait();
        f1_d = dalloc<uint8_t>(32);
        f2_d = dalloc<uint8_t>(32);
        cnt_d = dalloc<unsigned long long>(2);
        q.memset(cnt_d, 0, 16).wait();
    }
    std::fprintf(stderr, "[ncsy] no-sync decode MoE: %s\n", async_ok ? "on (all experts in VRAM or pinned RAM)" : "off");
}

void Engine::alloc_state() {
    int gi = 0, di = 0;
    for (int lid : lids) {
        const std::string pf = "layers." + std::to_string(lid) + ".";
        if (has(pf + "attention.w_gdp_in.weight")) gdp_idx[lid] = gi++;
        else if (has(pf + "attention.wq.weight")) dsa_idx[lid] = di++;
    }
    for (int i = 0; i < gi; ++i) {
        gdp_S.push_back(dalloc<float>(24 * 64 * 128));
        gdp_prev.push_back(dalloc<float>(3 * 16896));
    }
    for (int i = 0; i < di; ++i) {
        kc.push_back(dalloc<float>(static_cast<size_t>(o.max_ctx) * 256));
        vc.push_back(dalloc<float>(static_cast<size_t>(o.max_ctx) * 256));
        ikc.push_back(dalloc<float>(static_cast<size_t>(o.max_ctx) * 128));
    }
    const size_t C = CH;
    st_a = dalloc<float>(C * 3 * D); st_b = dalloc<float>(C * 3 * D); st_m = dalloc<float>(C * 3 * D);
    xa = dalloc<float>(C * D); xb = dalloc<float>(C * D); xt = dalloc<float>(C * 4096);
    proj = dalloc<float>(C * 18528); co = dalloc<float>(C * 16896);
    qn = dalloc<float>(C * 24 * 128); kn = dalloc<float>(C * 72 * 128); beta = dalloc<float>(C * 72); decay = dalloc<float>(C * 24);
    gout = dalloc<float>(C * 24 * 64); gu = dalloc<float>(C * 1536);
    qd = dalloc<float>(C * 4096); ikr = dalloc<float>(C * 128); ato = dalloc<float>(C * 4096);
    glog = dalloc<float>(C * 512); wts = dalloc<float>(C * 10); zin = dalloc<float>(C * 768);
    eo = dalloc<float>(C * 10 * 768); zr = dalloc<float>(C * 768); zn = dalloc<float>(C * 768);
    ur = dalloc<float>(C * 3072); us = dalloc<float>(C * 3072); um = dalloc<float>(C * 3072); uf = dalloc<float>(C * 3072);
    hbuf = dalloc<float>(C * 12288); xin = dalloc<float>(C * 768); obuf = dalloc<float>(C * 768);
    emb = dalloc<float>(C * 3072); hfin = dalloc<float>(C * 3072);
    logits = dalloc<float>(static_cast<size_t>(64) * V);
    ids_d = dalloc<int32_t>(C); idx_d = dalloc<int32_t>(C * 10); rows_d = dalloc<int32_t>(C * 10); pos_d = dalloc<int32_t>(C * 10);
    am_d = dalloc<int32_t>(16); sel_d = dalloc<int32_t>(C * 2048);
    qin = dalloc<float>(C * 3072); qi = dalloc<float>(C * 512); wi = dalloc<float>(C * 4);
    scores = dalloc<float>(C * static_cast<size_t>(o.max_ctx));
    dpart = dalloc<float>(16 * 32 * 258);
    dsc = dalloc<float>(16 * 2048);
    cur = st_a; alt = st_b;
    std::fprintf(stderr, "[ncsy] state buffers done, device bytes tracked %.2f GiB (ctx %d, chunk %d)\n", tracked_bytes / 1073741824.0, o.max_ctx, CH);
    reset();
}

void Engine::reset() {
    past = 0;
    for (auto p : gdp_S) q.memset(p, 0, 24 * 64 * 128 * 4);
    for (auto p : gdp_prev) q.memset(p, 0, 3 * 16896 * 4);
    q.wait();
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
    GEMV_T(pf + "w_gdp_in.weight", xa, proj, Tn);
    static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;  // timing experiments only (wrong output)
    if (!(Tn == 1 && (abl & 16))) {
    gdp_conv(q, proj, 18528, gdp_prev[gi], reinterpret_cast<const uint16_t*>(T(pf + "w_conv1d.weight").dev), co, Tn, 16896);
    gdp_prep(q, co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, Tn);
    gdp_scan(q, gdp_S[gi], qn, kn, co, beta, decay, gout, Tn);
    gdp_post(q, gout, proj, 18528, reinterpret_cast<const float*>(T(pf + "o_norm.weight").dev), gu, Tn);
    }
    GEMV_T(pf + "wo.weight", gu, um, Tn);
}

void Engine::dsa_layer(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".attention.";
    const int di = dsa_idx.at(lid);
    double tt = now_s();
    // xa holds the raw normalized input; wq needs the rotated copy
    q.memcpy(xt, xa, sizeof(float) * static_cast<size_t>(Tn) * D);
    {
        const Tensor& t = T(pf + "wq.weight");
        if (t.fwht) fwht128(q, xt, static_cast<size_t>(Tn) * (t.cols / 128));
        mm(t.code, t.dev, t.rows, t.cols, xt, qd, Tn);
    }
    float* Kp = kc[di] + static_cast<size_t>(past) * 256;
    float* Vp = vc[di] + static_cast<size_t>(past) * 256;
    { const Tensor& t = T(pf + "wk.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, Kp, Tn); }
    { const Tensor& t = T(pf + "wv.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, Vp, Tn); }
    { const Tensor& t = T(pf + "indexer.wk.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, ikr, Tn); }
    layernorm_rows(q, ikr, reinterpret_cast<const float*>(T(pf + "indexer.k_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.k_norm.bias").dev),
                   ikc[di] + static_cast<size_t>(past) * 128, Tn, 128, 1e-6f);
    tick("dsa_qkv", tt); tt = now_s();
    const int kvlen = past + Tn;
    const int32_t* sel = nullptr;
    if (kvlen > 2048) {
        layernorm_rows(q, xa, reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.bias").dev), qin, Tn, D, 1e-6f);
        { const Tensor& t = T(pf + "indexer.wq_b.weight"); mm(t.code, t.dev, t.rows, t.cols, qin, qi, Tn); }
        { const Tensor& t = T(pf + "indexer.weights_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, wi, Tn); }
        scale_inplace(q, wi, static_cast<size_t>(Tn) * 4, 0.04419417382415922f);  // 512^-0.5
        dsa_scores(q, qi, wi, ikc[di], scores, static_cast<size_t>(o.max_ctx), Tn, past);
        dsa_topk(q, scores, static_cast<size_t>(o.max_ctx), sel_d, Tn, past, 2048);
        sel = sel_d;
    }
    tick("dsa_indexer", tt); tt = now_s();
    static const int abl2 = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
    static const bool old_dsa = std::getenv("NCSY_OLD_DSA") != nullptr;
    if (Tn == 1 && (abl2 & 64)) {} else if (Tn == 1 && !old_dsa) dsa_attn_decode2(q, qd, kc[di], vc[di], sel, 2048, ato, past, dsc, dpart);
    else if (Tn == 1) dsa_attn_decode(q, qd, kc[di], vc[di], sel, 2048, ato, past, dpart);
    else dsa_attn(q, qd, kc[di], vc[di], sel, 2048, ato, Tn, past);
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
    { const Tensor& t = T(pf + "gate.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, glog, Tn); }
    moe_route(q, glog, reinterpret_cast<const float*>(T(pf + "router_biases").dev), idx_d, wts, Tn, 3.16f);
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

void Engine::run_block(int bi, int Tn, int) {
    const int lid = lids[bi];
    const std::string pf = "layers." + std::to_string(lid) + ".";
    float* pre = cur;
    float* mid = pre;
    double t0;
    if (has(pf + "attention_norm.weight")) {
        float a[3], w[3], g[3];
        coeffs(*this, pf + "attention_connection.reader.read_logit", pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit", a, w, g);
        t0 = now_s();
        if (!(Tn == 1 && (g_abl & 32))) wide_read_rms(q, pre, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "attention_norm.weight").dev), xa, Tn, D, 1e-5f);
        if (has(pf + "attention.w_gdp_in.weight")) { gdp_layer(lid, Tn); tick("gdp", t0); }
        else { dsa_layer(lid, Tn); tick("dsa", t0); }
        if (!(Tn == 1 && (g_abl & 32))) wide_write(q, pre, um, st_m, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
        mid = st_m;
    }
    if (has(pf + "ffn_norm.weight")) {
        float a[3], w[3], g[3];
        coeffs(*this, pf + "ffn_connection.reader.read_logit", pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", a, w, g);
        t0 = now_s();
        if (!(Tn == 1 && (g_abl & 32))) wide_read_rms(q, mid, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "ffn_norm.weight").dev), xb, Tn, D, 1e-5f);
        if (has(pf + "ffn.ffn.w1.weight")) {
            dense_ffn(lid, Tn);
            tick("dense", t0);
        } else {
            float sa[3], sw[3], sg[3];
            for (int s = 0; s < 3; ++s) sa[s] = static_cast<float>(sigm(hostf(pf + "shortcut_moe_reader.read_logit", s)));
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

void Engine::prefill_chunk(const int32_t* ids, int n, bool want_logits, int nlog) {
    q.memcpy(ids_d, ids, n * 4);
    const Tensor& te = T("tok_embeddings.weight");
    embed_rows(q, te.code, te.dev, ids_d, emb, n, D, e8p);
    if (te.fwht) fwht128(q, emb, static_cast<size_t>(n) * (D / 128));
    spread3(q, emb, cur, n, D);
    static const bool trace = std::getenv("NCSY_TRACE") != nullptr;
    if (trace) trace_state(*this, -1, n, "embed");
    for (size_t bi = 0; bi < lids.size(); ++bi) {
        run_block(static_cast<int>(bi), n, past);
        if (trace) trace_state(*this, lids[bi], n, "block");
    }
    past += n;
    if (all_cb) {
        // logits of every position of this chunk, 32 rows at a time (golden / KL runs)
        float a[3];
        for (int s = 0; s < 3; ++s) a[s] = static_cast<float>(sigm(hostf("wide_residual_readout.read_logit", s)));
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
        float a[3];
        for (int s = 0; s < 3; ++s) a[s] = static_cast<float>(sigm(hostf("wide_residual_readout.read_logit", s)));
        const int r0 = n - nlog;
        wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin, nlog, D, 1e-5f);
        const Tensor& to = T("output.weight");
        if (to.fwht) fwht128(q, hfin, static_cast<size_t>(nlog) * (D / 128));
        mm(to.code, to.dev, to.rows, to.cols, hfin, logits, nlog);
        tick("lm_head", t0);
    }
}

void Engine::forward(const int32_t* ids, int n, std::vector<float>* out, int nlog) {
    int done = 0;
    while (done < n) {
        const int c = std::min(CH, n - done);
        const bool last = (done + c == n);
        prefill_chunk(ids + done, c, last, last ? std::min(nlog, std::min(c, 64)) : 0);
        done += c;
    }
    if (out) {
        out->resize(static_cast<size_t>(std::min(nlog, 64)) * V);
        q.memcpy(out->data(), logits, out->size() * 4).wait();
    } else if (n > 1) q.wait();  // a single token is followed by the argmax / logits read (one wait per token); the counters of the no-sync MoE are folded by fold_counters()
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
    // argmax of the last logits row (row index = number of rows computed - 1 is handled by the caller: nlog==1 -> row 0)
    argmax_rows(q, logits, V, am_d, 1);
    int32_t r;
    q.memcpy(&r, am_d, 4).wait();
    return r;
}

}  // namespace ncsy
