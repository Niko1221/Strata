// ncx_peer_engine.inc - Engine::setup_experts_peer (included by ncx_main.cu after the Engine definition; nc-peer lane)
//
// The default split must fit both shards. --peer-pool keeps only the peer shard static
// and returns to setup_experts() to size the primary pool after transport allocations.
void Engine::setup_experts_peer() {
    const double t0 = now_s();
    std::string err;
    // NCX_PEER_STRICT=1 keeps the old behaviour (exit 6 when the split cannot be set up); without it the engine falls back to
    // running every expert on GPU0 alone, exactly as if --peer-device had not been given.
    const char* strict_env = std::getenv("NCX_PEER_STRICT");
    const bool strict = strict_env && *strict_env && std::atoi(strict_env) != 0;
    auto one_card = [&](const char* why) {
        std::fprintf(stderr, "[ncx] peer: %s; running the experts on GPU0 alone (as without --peer-device). NCX_PEER_STRICT=1 exits instead\n", why);
        const int dev1 = peer_dev;
        const bool p2p = peer && peer->p2p();
        peer.reset();
        if (dev1 > 0 && cudaSetDevice(dev1) == cudaSuccess) {
            if (p2p && cudaSetDevice(0) == cudaSuccess) { cudaDeviceDisablePeerAccess(dev1); cudaSetDevice(dev1); }
#if defined(STRATA_USE_HIP)
            (void)hipDeviceReset();
#else
            cudaDeviceReset();
#endif
        }
        cudaGetLastError();
        peer_dev = -1;
        peer_pool = false;
        peer_own1.clear();
        peer_expert_count = 0;
        CK(cudaSetDevice(0));
        setup_experts();
    };
    peer.reset(new ncx::PeerExperts());
    if (!peer->init(pack, 0, peer_dev, Tmax, peer_staged, err, peer_pool)) {
        std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str());
        if (strict) std::exit(6);
        one_card("the peer card cannot be used");
        return;
    }
    {
        // Issue #10396: identify both primary and peer GPUs unambiguously by PCI bus ID and UUID.
        ncx::ArchInfo ai_peer;
        if (ncx::detect_arch(peer_dev, ai_peer)) {
            std::fprintf(stderr, "[ncx] peer devices: dev0 %s [pci=%s%s%s] <-> dev%d %s [pci=%s%s%s, VRAM %.1f GiB]\n",
                         arch.name.c_str(), arch.pci_bus_id.empty() ? "?" : arch.pci_bus_id.c_str(),
                         arch.uuid.empty() ? "" : " uuid=", arch.uuid.empty() ? "" : arch.uuid.c_str(),
                         peer_dev, ai_peer.name.c_str(), ai_peer.pci_bus_id.empty() ? "?" : ai_peer.pci_bus_id.c_str(),
                         ai_peer.uuid.empty() ? "" : " uuid=", ai_peer.uuid.empty() ? "" : ai_peer.uuid.c_str(),
                         ai_peer.vram_bytes / 1073741824.0);
        }
    }
    CK(cudaSetDevice(0));
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
    size_t history_reserve = 0;
    if (want_hist) {
        size_t ngdp = 0;
        for (const auto& l : L) if (l.mixer == 1) ++ngdp;
        history_reserve = gdp_history_bytes(ngdp);
    }
    const double vision_res = vision_loaded_gpu ? 0.0 : vision_gib_plan;
    const size_t reserve0 = (size_t)(acfg.reserve_gib * 1073741824.0) + (size_t)((vision_res + mtp_gib_plan) * 1073741824.0) + history_reserve + (96ull << 20);
    uint64_t cap[2];
    const size_t cap0_budget = budget_total > used_now + reserve0 ? budget_total - used_now - reserve0 : 0;
    const size_t cap0_free = fb > reserve0 ? fb - reserve0 : 0;
    cap[0] = std::min(cap0_budget, cap0_free);
    {
        size_t f1 = peer->peer_free_bytes();
        size_t t1 = 0;
        CK(cudaSetDevice(peer_dev));
        size_t fx = 0;
        cudaMemGetInfo(&fx, &t1);
        CK(cudaSetDevice(0));
        size_t b1 = t1;
        if (vram_cap1_gib > 0) b1 = std::min<size_t>(t1, (size_t)(vram_cap1_gib * 1073741824.0));
        const size_t used1 = t1 - f1;
        const size_t reserve1 = (size_t)(0.375 * 1073741824.0) + (96ull << 20);
        cap[1] = b1 > used1 + reserve1 ? b1 - used1 - reserve1 : 0;
    }
    double share0 = peer_share0 > 0 ? peer_share0 : 0.25;
    ncx::PeerPlan pp;
#if !defined(STRATA_USE_HIP)
    // #12512 (NCX_PEER_HEAD_SPLIT): 50/50 split LM head across GPU 0 and GPU 1 when peer has headroom.
    // Auto-ON by default on CUDA when experts still fit; drops cleanly if the expert plan needs the room.
    const char* hs_env = std::getenv("NCX_PEER_HEAD_SPLIT");
    const bool want_head_split = (!hs_env || std::atoi(hs_env) != 0);
    const auto* out_t = tensor("output.weight");
    const bool r4_head = (out_t && lm_head.code != 0 && lm_head.code != out_t->code && ncx::code_is_gguf_iq(lm_head.code));
    const size_t head_est = want_head_split ? ncx::PeerExperts::estimate_head_bytes(pack, VOCAB - VOCAB / 2, H, r4_head) : 0;
    auto try_init_peer_head = [&]() {
        if (!want_head_split || !peer || !lm_head.N) return;
        size_t f1_now = peer->peer_free_bytes();
        if (f1_now < head_est + (128ull << 20)) {
            std::fprintf(stderr, "[ncx] peer-head-split: skipped (peer free %.2f GiB < need %.2f GiB)\n",
                         f1_now / 1073741824.0, (head_est + (128ull << 20)) / 1073741824.0);
            return;
        }
        std::string herr;
        const int n0 = VOCAB / 2;
        const int n1 = VOCAB - n0;
        if (peer->init_head(pack, n0, n1, H, r4_head, use_fused, sm120_v3_trunk_on, herr)) {
            lm_head_lo = lm_head;
            lm_head_lo.N = n0;
            const char* chk_env = std::getenv("NCX_PEER_HEAD_SPLIT_CHECK");
            peer_head_check_rem = (chk_env && std::atoi(chk_env) > 0) ? std::atoi(chk_env) : 0;
            std::fprintf(stderr, "[ncx] peer-head-split ON (#12512, %s): GPU0 rows [0,%d) + GPU%d rows [%d,%d) (%.1f MiB on GPU%d)\n",
                         peer->p2p() ? "P2P" : "host-staged", n0, peer_dev, n0, VOCAB,
                         peer->head_bytes() / 1048576.0, peer_dev);
        } else {
            std::fprintf(stderr, "[ncx] peer-head-split: disabled (%s)\n", herr.c_str());
        }
    };
#else
    auto try_init_peer_head = [&]() {};
    const size_t head_est = 0;
#endif
    if (peer_pool) {
        // Reserve room on peer GPU for 50/50 split LM head if peer has >= 2 GiB left for experts
        uint64_t cap1_exp = (head_est > 0 && cap[1] > head_est + (2ull << 30)) ? (cap[1] - head_est) : cap[1];
        if (!ncx::peer_plan_pool(pack, cap1_exp, pp, err)) {
            std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str());
            if (strict) std::exit(6);
            one_card("no expert fits in the peer VRAM budget");
            return;
        }
        if (!peer->load_peer_only(pack, pp, err)) { std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str()); std::exit(8); }
        peer_own1.swap(pp.owner);
        peer_expert_count = (int)std::count(peer_own1.begin(), peer_own1.end(), 1);
        try_init_peer_head();
        return;
    }
    uint64_t cap_plan[2] = {cap[0], cap[1]};
    if (head_est > 0 && cap[1] > head_est && (double)cap[0] + (double)(cap[1] - head_est) >= (double)pack.sec_len[4] + (double)(128ull << 20)) {
        cap_plan[1] = cap[1] - head_est;  // reserve room for split LM head only when all experts still fit in full EP-2
    }
    if (!ncx::peer_plan_owner(pack, cap_plan, share0, pp, err)) {
        std::fprintf(stderr, "[ncx] peer: %s (experts %.2f GiB, room %.2f GiB on GPU0 + %.2f GiB on GPU%d)\n", err.c_str(), pack.sec_len[4] / 1073741824.0,
                     cap[0] / 1073741824.0, cap[1] / 1073741824.0, peer_dev);
        if (strict || !pp.out_of_room) std::exit(6);
        // Issue #11405: when full EP-2 does not fit across both GPUs (e.g., Ultra 47 GiB on 2x 20 GB RTX 3080),
        // automatically switch to PEER-POOL (static hot shard on GPU1 + pool/RAM tier on GPU0) instead of abandoning GPU1.
        const bool no_auto_pool = std::getenv("NCX_PEER_NO_AUTO_POOL") && std::atoi(std::getenv("NCX_PEER_NO_AUTO_POOL")) != 0;
        if (!no_auto_pool && cap[1] >= (256ull << 20)) {
            peer.reset();
            peer.reset(new ncx::PeerExperts());
            uint64_t cap1_pool = (head_est > 0 && cap[1] > head_est + (2ull << 30)) ? (cap[1] - head_est) : cap[1];
            if (peer->init(pack, 0, peer_dev, Tmax, peer_staged, err, /*pool=*/true) &&
                ncx::peer_plan_pool(pack, cap1_pool, pp, err) &&
                peer->load_peer_only(pack, pp, err)) {
                peer_pool = true;
                peer_own1.swap(pp.owner);
                peer_expert_count = (int)std::count(peer_own1.begin(), peer_own1.end(), 1);
                std::fprintf(stderr, "[ncx] peer: full EP-2 did not fit; auto-switched to PEER-POOL (GPU%d holds %d experts, %.2f GiB; GPU0 builds pool+RAM)\n",
                             peer_dev, peer_expert_count, pp.bytes[1] / 1073741824.0);
                try_init_peer_head();
                CK(cudaSetDevice(0));
                return;
            }
            std::fprintf(stderr, "[ncx] peer: auto PEER-POOL fallback failed (%s)\n", err.c_str());
        }
        one_card("the experts do not fit the two cards");
        return;
    }
    ncx::ExpDesc* d_tab0 = nullptr;
    if (!peer->load_shards(pack, pp, d_tab0, err)) { std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str()); std::exit(8); }
    CK(cudaSetDevice(0));
    bytes_experts = (size_t)peer->shard_bytes(0);
    tier.full = true;  // fully resident: bench stats report hit rate 1.0 and no SSD reads
    tier.slot_bytes = 0;
    std::fprintf(stderr,
                 "[ncx] experts: PEER EP-2 (%s), GPU0 %.2f GiB (%.1f%% of bytes, heat share %.3f, target %.2f) + GPU%d %.2f GiB; room was %.2f / %.2f GiB; load %.1fs\n",
                 peer->p2p() ? "P2P direct" : "host-staged", peer->shard_bytes(0) / 1073741824.0, 100.0 * (double)pp.bytes[0] / (double)(pp.bytes[0] + pp.bytes[1]),
                 pp.share0, share0, peer_dev, peer->shard_bytes(1) / 1073741824.0, cap[0] / 1073741824.0, cap[1] / 1073741824.0, now_s() - t0);
    try_init_peer_head();
}

// Cross-process expert helper (--rhelper NAME): the experts this card cannot hold live in a helper process on another card
// (any vendor: the HIP ncx on an AMD card started with --rhelper-serve NAME), reached through /dev/shm (ncx_rh.hpp). Same EP-2 call sites as
// the in-process peer. When everything fits on the two cards this card runs FULL (graphs on); otherwise the
// helper takes the hottest experts it can hold and this card pools the rest as without a helper. Without a reachable helper the
// engine runs alone.
void Engine::setup_experts_rhelper() {
    rh_asked = true;
    const double t0 = now_s();
    std::string err;
    auto alone = [&](const char* why) {
        std::fprintf(stderr, "[ncx] rhelper %s: %s; running without the helper\n", rh_name.c_str(), why);
        peer.reset();
        rh_name.clear();
        peer_pool = false;
        peer_own1.clear();
        peer_expert_count = 0;
        CK(cudaSetDevice(0));
    };
    // --rhelper-wait: a helper that is still starting is waited for this long
    bool ok = false, said = false, starting = false;
    for (;;) {
        peer.reset(new ncx::PeerExperts());
        ok = peer->init_remote(pack, Tmax, std::max(Tmax, pp_max), rh_name, err, starting);
        if (ok || !starting || now_s() - t0 >= rh_wait_s) break;  // a dead or hung helper is not waited for
        if (!said) std::fprintf(stderr, "[ncx] rhelper: %s; waiting up to %.0f s for the helper\n", err.c_str(), rh_wait_s);
        said = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    if (!ok) {
        std::fprintf(stderr, "[ncx] rhelper: %s\n", err.c_str());
        alone("the helper cannot be used");
        return;
    }
    pp_max = std::min(pp_max, peer->remote_rows());  // a prompt chunk that pp_begin borrows goes to the helper as one forward
    CK(cudaSetDevice(0));
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
    size_t history_reserve = 0;
    if (want_hist) {
        size_t ngdp = 0;
        for (const auto& l : L) if (l.mixer == 1) ++ngdp;
        history_reserve = gdp_history_bytes(ngdp);
    }
    // FULL mode cannot give pool slots back to a growing KV cache: keep its whole reservation free
    const size_t kv_grow = kv_elastic && kv_arena.reserved_bytes() > kv_arena.mapped_bytes() ? kv_arena.reserved_bytes() - kv_arena.mapped_bytes() : 0;
    const double vision_res = vision_loaded_gpu ? 0.0 : vision_gib_plan;
    const size_t reserve0 = (size_t)(acfg.reserve_gib * 1073741824.0) + (size_t)((vision_res + mtp_gib_plan) * 1073741824.0) + history_reserve + kv_grow + (96ull << 20);
    uint64_t cap[2];
    const size_t cap0_budget = budget_total > used_now + reserve0 ? budget_total - used_now - reserve0 : 0;
    const size_t cap0_free = fb > reserve0 ? fb - reserve0 : 0;
    cap[0] = std::min(cap0_budget, cap0_free);
    cap[1] = peer->remote_free_bytes();
    bool pool = false;
    double share0 = peer_share0 > 0 ? peer_share0 : 0.25;
    ncx::PeerPlan pp;
    if (!ncx::peer_plan_owner(pack, cap, share0, pp, err)) {
        if (!pp.out_of_room) { std::fprintf(stderr, "[ncx] rhelper: %s\n", err.c_str()); std::exit(6); }
        std::fprintf(stderr, "[ncx] rhelper: experts %.2f GiB do not fit %.2f GiB here + %.2f GiB on the helper: helper takes its hottest share, this card pools the rest\n",
                     pack.sec_len[4] / 1073741824.0, cap[0] / 1073741824.0, cap[1] / 1073741824.0);
        pool = true;
    }
    if (pool && !ncx::peer_plan_pool(pack, cap[1], pp, err)) {
        std::fprintf(stderr, "[ncx] rhelper: %s\n", err.c_str());
        alone("no expert fits the helper's VRAM");
        return;
    }
    ncx::ExpDesc* d_tab0 = nullptr;
    if (!peer->load_remote(pack, pp, pool, CLAMP, d_tab0, err)) {
        std::fprintf(stderr, "[ncx] rhelper: %s\n", err.c_str());
        std::exit(8);  // this card's shard may be half uploaded: let the server restart the engine
    }
    CK(cudaSetDevice(0));
    if (pool) {
        peer_pool = true;
        peer_own1.swap(pp.owner);
        peer_expert_count = (int)std::count(peer_own1.begin(), peer_own1.end(), 1);
        std::fprintf(stderr, "[ncx] rhelper %s (%s): helper holds %d experts (%.2f GiB, loaded in %.1fs); this card pools the rest\n", rh_name.c_str(), peer->remote_dev(),
                     peer_expert_count, peer->shard_bytes(1) / 1073741824.0, peer->remote_load_s());
        return;
    }
    bytes_experts = (size_t)peer->shard_bytes(0);
    peer_expert_count = (int)std::count(pp.owner.begin(), pp.owner.end(), 1);
    tier.full = true;
    tier.slot_bytes = 0;
    std::fprintf(stderr,
                 "[ncx] experts: RHELPER EP-2 via /dev/shm/%s, GPU0 %.2f GiB (%.1f%% of bytes, heat share %.3f, target %.2f) + helper %s %.2f GiB (%d experts, loaded in %.1fs); room was %.2f / %.2f GiB; %.1fs\n",
                 rh_name.c_str(), peer->shard_bytes(0) / 1073741824.0, 100.0 * (double)pp.bytes[0] / (double)(pp.bytes[0] + pp.bytes[1]), pp.share0, share0,
                 peer->remote_dev(), peer->shard_bytes(1) / 1073741824.0, peer_expert_count, peer->remote_load_s(), cap[0] / 1073741824.0, cap[1] / 1073741824.0, now_s() - t0);
}
