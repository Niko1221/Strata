// Dev-only: where does a window first make a non-finite number.  Included by src/engine/window.cpp ONLY in a build with -DSTRATA_METAL_DEV_TOOLS=ON (CMake option,
// OFF by default): a release build has none of this code and reads no STRATA_METAL_NANSCAN.  See engine/metal/tools/NANSCAN.md.
//
// STRATA_METAL_NANSCAN=T: once, after the first head window of T tokens, the window's dispatch list is run again as prefixes that end at every barrier group;
// after each prefix the residual (R_), the FFN write (bo_), the normalised plane (xn_) and the attention / GDN / router buffers are scanned for NaN / Inf.
// The first group that makes one is printed with its dispatches and the weight tensors they read.  The window's buffers are cleared and the embedding
// rows are written again before every prefix (the GPU rewrites R_ in place), so a stale value of the complete window is never read as this prefix's.
// Found UD-Q8_K_XL's mixed-type hyper-connection bug (first non-finite after gr_up blk.0.hc_attn_up).
void Window::nanscan(const std::vector<mtl::Dispatch>& ds, int Tn, const int32_t* tokens) {
    std::map<const mtl::Pipeline*, std::string> pname;
    for (const auto& [k, v] : pcache_) pname[&v] = k.substr(0, k.find('#'));
    std::map<uint64_t, std::string> tname;
    for (const auto& [k, v] : f_.tensors) tname[v.offset] = k;
    std::vector<size_t> gs;
    for (size_t i = 0; i < ds.size(); ++i) if (i == 0 || ds[i].barrier) gs.push_back(i);
    gs.push_back(ds.size());
    auto bad = [&](const mtl::Buffer& b, size_t nfl) {
        size_t n = 0;
        const float* p = b.as<float>();
        for (size_t i = 0; i < nfl; ++i) if (!std::isfinite(p[i])) ++n;
        return n;
    };
    std::fprintf(stderr, "strata metal nanscan: T%d, %zu dispatches in %zu groups\n", Tn, ds.size(), gs.size() - 1);
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    for (size_t j = 1; j < gs.size(); ++j) {
        std::memset(bo_.ptr, 0, bo_.bytes);
        std::memset(xn_.ptr, 0, xn_.bytes);
        for (const mtl::Buffer* zb : {&XA_.b, &qkvL_, &zL_, &alL_, &beL_, &XY_.b, &XF_.b, &logits_, &yg_}) std::memset(zb->ptr, 0, zb->bytes);
        for (int t = 0; t < Tn; ++t) {
            float* r = R_.as<float>() + (size_t) t * HC * N;
            ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, r, N);
            for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
        }
        cx_->run_graph(ds, gs[j]);
        const size_t nR = bad(R_, (size_t) Tn * HC * N), nB = bad(bo_, (size_t) Tn * N), nX = bad(xn_, (size_t) Tn * HC * N);
        const size_t nXA = bad(XA_.b, (size_t) Tn * N), nQ = bad(qkvL_, (size_t) Tn * G_CONV), nZ = bad(zL_, (size_t) Tn * G_ZV), nXY = bad(XY_.b, (size_t) Tn * G_ZV),
                     nXF = bad(XF_.b, (size_t) Tn * N), nL = bad(logits_, (size_t) Tn * 256);
        if (nR + nB + nX + nXA + nQ + nZ + nXY + nXF + nL == 0) continue;
        std::fprintf(stderr, "strata metal nanscan: non-finite counts: XA %zu qkv %zu z %zu XY %zu XF %zu router %zu\n", nXA, nQ, nZ, nXY, nXF, nL);
        std::fprintf(stderr, "strata metal nanscan: first non-finite after group %zu (R %zu, bo %zu, xn %zu); its dispatches:\n", j - 1, nR, nB, nX);
        for (size_t i = gs[j - 1]; i < gs[j]; ++i) {
            std::string w;
            for (const auto& a : ds[i].args) if (a.buf && a.buf->handle == W_.handle) { auto it = tname.find(a.off); if (it != tname.end()) w += " " + it->second; }
            std::fprintf(stderr, "    %zu: %s%s\n", i, pname.count(ds[i].p) ? pname[ds[i].p].c_str() : "?", w.c_str());
        }
        return;
    }
    std::fprintf(stderr, "strata metal nanscan: no non-finite in R / bo / xn after any group of this window\n");
}
