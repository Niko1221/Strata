// =============================================================================
// engine/src/nemochonk/pack/metal/nc_vision_metal.inc
//
// #12663: Native Apple Silicon Metal GPU Pixtral Vision Encoder (FP32, Metal 3.2+).
// Mirrors engine/src/nemochonk/ncx/ncx_vision.cu: S8_K transformer weights stay compact
// in one Metal shared buffer (262 B / 256 weights) and decode + optional inverse FWHT128
// into a single 48 MiB FP32 scratch buffer right before each MPSMatrixMultiplication GEMM.
// Pure Metal 3.2 compute kernels + MPSMatrixMultiplication (zero mpp::tensor_ops): runs on
// M1/M2/M3/M4/M5 and Paravirtual Macs with Dynamic Elastic Vision (warm-keep or on-demand
// 0 MiB idle + immediate post-encode activation release).
// =============================================================================
#pragma once

struct MetalVision {
    struct QMat {
        size_t off = 0;  // byte offset inside wbuf (256B-aligned)
        int N = 0, K = 0;
        bool fwht = false;
    };
    struct BMat {
        size_t off = 0;  // byte offset inside wbuf (256B-aligned, BF16)
        int N = 0, K = 0;
    };
    struct Layer {
        size_t attn_norm = 0, ffn_norm = 0;  // F32 offsets inside wbuf
        QMat wq, wk, wv, wo, w1, w2, w3;
    };

    // Kernel parameter structs matching nc_kernels.metal
    struct NcvIm2colP { uint32_t h, w, wp, n; };
    struct NcvNormP   { uint32_t D; float eps; };
    struct NcvRopeP   { uint32_t n, wp; };
    struct NcvSoftP   { uint32_t n, rows, sn_stride; float scale; };
    struct NcvCntP    { uint32_t cnt; };
    struct NcvUnfoldP { uint32_t wp, gw, D; };
    struct NcvDecS8P  { uint32_t N, K, fwht, pad; };

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    std::function<id<MTLComputePipelineState>(const char*)> get_pso;
    std::function<id<MTLBuffer>(size_t)> alloc_buf;

    id<MTLBuffer> wbuf = nil;
    id<MTLBuffer> wscr = nil;
    id<MTLBuffer> act  = nil;
    size_t weight_bytes = 0;
    size_t wscr_bytes   = 0;
    size_t act_bytes    = 0;
    size_t wscr_elems   = 0;

    BMat patch, merger, w_in, w_out;
    size_t ln_pre = 0, pre_mm = 0, d_fr = 0;
    std::vector<Layer> layers;
    std::map<uint64_t, MPSMatrixMultiplication*> mm_cache;

    ~MetalVision() {
        release_act();
        mm_cache.clear();
        wscr = nil;
        wbuf = nil;
    }

    void release_act() {
        act = nil;
        act_bytes = 0;
    }

    size_t resident_bytes() const {
        return (wbuf ? size_t([wbuf length]) : 0u) +
               (wscr ? size_t([wscr length]) : 0u) +
               (act  ? size_t([act  length]) : 0u);
    }

    static bool inspect_pack(const ncx::Pack& pk, size_t& out_est_weight_bytes, std::string& err) {
        if (!pk.find("vision_encoder.patch_conv.weight")) {
            err = "not a Vision pack (missing vision_encoder.patch_conv.weight)";
            return false;
        }
        size_t tot_w = 0, max_elems = 0;
        for (const auto& t : pk.tensors) {
            tot_w += (size_t)((t.bytes + 255ull) & ~255ull);
            max_elems = std::max<size_t>(max_elems, size_t(t.numel()));
        }
        out_est_weight_bytes = tot_w + 256u + max_elems * sizeof(float);
        return true;
    }

    static size_t estimate_act_bytes(int h, int w, bool is_m1 = false) {
        if (h <= 0 || w <= 0 || (h % 28) != 0 || (w % 28) != 0) return 0;
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const size_t sp_max = is_m1 ? (256ull << 20) : (640ull << 20);
        const size_t nn = size_t(n) * size_t(n);
        int hc = int(std::max<size_t>(1u, std::min<size_t>(16u, sp_max / std::max<size_t>(1u, nn * 8u))));
        while (hc > 1 && (16 % hc) != 0) --hc;
        const int rc = hc > 1 ? n : int(std::min<size_t>(size_t(n), std::max<size_t>(256u, (sp_max / std::max<size_t>(1u, size_t(n) * 8u)) / 256u * 256u)));
        const size_t sn = size_t(n) * size_t(rc);
        const size_t sn_stride = (sn + 63u) & ~size_t(63u);
        size_t off = 0;
        auto take = [&](size_t b) {
            size_t o = off;
            off += (b + 255u) & ~size_t(255u);
            return o;
        };
        const size_t nd = size_t(n) * D * 4u, nf = size_t(n) * FF * 4u;
        (void)take(size_t(3) * h * w * 4u);
        (void)take(size_t(n) * 588u * 4u);
        (void)take(nd); (void)take(nd); (void)take(nd);
        const size_t shared = off;
        (void)take(nd); (void)take(nd); (void)take(nd);
        (void)take(sn_stride * size_t(hc) * 4u);
        (void)take(sn_stride * size_t(hc) * 4u);
        const size_t attn_end = off;
        off = shared;
        (void)take(nf); (void)take(nf);
        const size_t ffn_end = off;
        off = shared;
        (void)take(size_t(nt) * 4u * D * 4u);
        (void)take(size_t(nt) * D * 4u);
        (void)take(size_t(nt) * 3072u * 4u);
        (void)take(size_t(nt) * 3072u * 4u);
        (void)take(size_t(nt) * 3072u * 2u);
        return std::max(off, std::max(attn_end, ffn_end)) + 8192u;
    }

    bool load(const ncx::Pack& pk, std::string& err) {
        err.clear();
        struct CopyItem { const uint8_t* src; size_t dst_off; size_t bytes; };
        std::vector<CopyItem> copies;
        size_t total = 0;
        wscr_elems = 0;

        auto get = [&](const std::string& name, int code) -> const ncx::Tensor* {
            const ncx::Tensor* t = pk.find(name);
            if (!t) err = "vision pack: missing tensor " + name;
            else if (t->code != code) {
                err = "vision pack: " + name + " has format " + t->fmt;
                t = nullptr;
            }
            return t;
        };
        auto stage = [&](const ncx::Tensor* t, size_t& out_off) -> bool {
            if (!t) return false;
            out_off = total;
            copies.push_back({pk.ptr(*t), out_off, size_t(t->bytes)});
            total += (size_t(t->bytes) + 255u) & ~size_t(255u);
            return true;
        };
        auto f32 = [&](const std::string& name, size_t& dst) -> bool {
            return stage(get(name, ncx::C_F32), dst);
        };
        auto bmat = [&](const std::string& name, BMat& m) -> bool {
            const ncx::Tensor* t = get(name, ncx::C_BF16);
            if (!t) return false;
            m.N = int(t->shape[0]);
            m.K = int(t->numel() / m.N);
            wscr_elems = std::max<size_t>(wscr_elems, size_t(m.N) * size_t(m.K));
            return stage(t, m.off);
        };
        auto qmat = [&](const std::string& name, QMat& m) -> bool {
            const ncx::Tensor* t = get(name, ncx::C_S8_K);
            if (!t) return false;
            m.N = int(t->shape[0]);
            m.K = int(t->shape[1]);
            m.fwht = t->fwht;
            const size_t n = size_t(m.N) * size_t(m.K);
            if ((n % 256u) != 0u || (m.K % 256) != 0 || size_t(t->bytes) != (n / 256u) * 262u) {
                err = "vision pack: " + name + " has unexpected S8_K shape/size";
                return false;
            }
            wscr_elems = std::max<size_t>(wscr_elems, n);
            return stage(t, m.off);
        };

        bool ok = bmat("vision_encoder.patch_conv.weight", patch) && f32("vision_encoder.ln_pre.weight", ln_pre);
        layers.clear();
        layers.resize(30);
        for (int l = 0; ok && l < 30; ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            Layer& L = layers[size_t(l)];
            ok = f32(p + "attention_norm.weight", L.attn_norm) && f32(p + "ffn_norm.weight", L.ffn_norm) &&
                 qmat(p + "attention.wq.weight", L.wq) && qmat(p + "attention.wk.weight", L.wk) &&
                 qmat(p + "attention.wv.weight", L.wv) && qmat(p + "attention.wo.weight", L.wo) &&
                 qmat(p + "feed_forward.w1.weight", L.w1) && qmat(p + "feed_forward.w2.weight", L.w2) &&
                 qmat(p + "feed_forward.w3.weight", L.w3);
        }
        ok = ok && f32("pre_mm_projector_norm.weight", pre_mm) &&
             bmat("patch_merger.merging_layer.weight", merger) &&
             bmat("vision_language_adapter.w_in.weight", w_in) &&
             bmat("vision_language_adapter.w_out.weight", w_out);
        if (!ok) return false;
        if (patch.N != 2048 || patch.K != 588 || merger.K != 8192 || w_in.N != 3072 || w_out.N != 3072) {
            err = "vision pack: unexpected projector shapes";
            return false;
        }

        // Reserve 256B at end of wbuf for the 64-float 2D RoPE inverse-frequency table.
        d_fr = total;
        total += 256u;

        // Verify all required pure Metal 3.2 vision PSOs exist before allocating buffers.
        static const char* kPsos[11] = {
            "ncv_im2col", "ncv_rmsnorm", "ncv_rope2d", "ncv_softmax", "ncv_add",
            "ncv_swiglu", "ncv_gelu", "ncv_unfold", "ncv_bf16_to_f32", "ncv_f32_to_bf16",
            "ncv_decode_s8k_f32"
        };
        for (const char* kname : kPsos) {
            if (!get_pso(kname)) {
                err = std::string("Metal vision kernel missing from metallib: ") + kname;
                return false;
            }
        }

        if (uint64_t(total) > uint64_t([dev maxBufferLength])) {
            err = "Metal vision weights exceed device maxBufferLength";
            return false;
        }
        wbuf = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
        if (!wbuf) {
            err = "Metal out of memory allocating vision weights (" + std::to_string(total >> 20) + " MiB)";
            return false;
        }
        wscr_bytes = wscr_elems * sizeof(float);
        wscr = alloc_buf(wscr_bytes);
        if (!wscr) {
            wbuf = nil;
            err = "Metal out of memory allocating vision decode scratch (" + std::to_string(wscr_bytes >> 20) + " MiB)";
            return false;
        }
        uint8_t* dst_base = (uint8_t*)[wbuf contents];
        for (const auto& c : copies) memcpy(dst_base + c.dst_off, c.src, c.bytes);
        float fr[64];
        for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, float(2 * j) / 128.0f);
        memcpy(dst_base + d_fr, fr, sizeof(fr));
        weight_bytes = total + wscr_bytes;
        return true;
    }

    MPSMatrixMultiplication* get_mm(bool trans_r, uint32_t M, uint32_t N, uint32_t K) {
        const uint64_t key = (trans_r ? (1ull << 62) : 0ull) ^
                             (uint64_t(M) << 40) ^ (uint64_t(N) << 20) ^ uint64_t(K);
        auto it = mm_cache.find(key);
        if (it != mm_cache.end()) return it->second;
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                                        transposeLeft:NO
                                                                       transposeRight:(trans_r ? YES : NO)
                                                                           resultRows:M
                                                                        resultColumns:N
                                                                      interiorColumns:K
                                                                                alpha:1.0
                                                                                 beta:0.0];
        mm_cache[key] = mm;
        return mm;
    }

    void encode_gemm_nt(id<MTLCommandBuffer> cb,
                        id<MTLBuffer> A, size_t a_off, uint32_t M, uint32_t K, uint32_t ldx,
                        id<MTLBuffer> B, size_t b_off, uint32_t N,
                        id<MTLBuffer> C, size_t c_off) {
        MPSMatrixMultiplication* mm = get_mm(true, M, N, K);
        MPSMatrixDescriptor* da = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:size_t(ldx) * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* db = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:size_t(K) * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:size_t(N) * 4u dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:A offset:a_off descriptor:da];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:B offset:b_off descriptor:db];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:C offset:c_off descriptor:dc];
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    }

    void encode_qlinear(id<MTLCommandBuffer> cb, const QMat& m, size_t x_off, uint32_t M, size_t y_off) {
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:get_pso("ncv_decode_s8k_f32")];
        [ce setBuffer:wbuf offset:m.off atIndex:0];
        [ce setBuffer:wscr offset:0 atIndex:1];
        NcvDecS8P p{uint32_t(m.N), uint32_t(m.K), m.fwht ? 1u : 0u, 0u};
        [ce setBytes:&p length:sizeof(p) atIndex:2];
        const size_t nthr = size_t(m.N) * size_t(m.K >> 7) * 32u;
        [ce dispatchThreads:MTLSizeMake(nthr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
        encode_gemm_nt(cb, act, x_off, M, uint32_t(m.K), uint32_t(m.K), wscr, 0, uint32_t(m.N), act, y_off);
    }

    void encode_blinear(id<MTLCommandBuffer> cb, const BMat& m, size_t x_off, uint32_t M, uint32_t ldx, size_t y_off) {
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:get_pso("ncv_bf16_to_f32")];
        [ce setBuffer:wbuf offset:m.off atIndex:0];
        [ce setBuffer:wscr offset:0 atIndex:1];
        NcvCntP p{uint32_t(size_t(m.N) * size_t(m.K))};
        [ce setBytes:&p length:sizeof(p) atIndex:2];
        [ce dispatchThreads:MTLSizeMake(p.cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
        encode_gemm_nt(cb, act, x_off, M, uint32_t(m.K), ldx, wscr, 0, uint32_t(m.N), act, y_off);
    }

    void encode_rmsnorm(id<MTLCommandBuffer> cb, size_t x_off, size_t w_off, uint32_t n, uint32_t D, float eps, size_t y_off) {
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:get_pso("ncv_rmsnorm")];
        [ce setBuffer:act offset:x_off atIndex:0];
        [ce setBuffer:wbuf offset:w_off atIndex:1];
        [ce setBuffer:act offset:y_off atIndex:2];
        NcvNormP p{D, eps};
        [ce setBytes:&p length:sizeof(p) atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
    }

    void encode_add(id<MTLCommandBuffer> cb, size_t h_off, size_t y_off, uint32_t cnt) {
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:get_pso("ncv_add")];
        [ce setBuffer:act offset:h_off atIndex:0];
        [ce setBuffer:act offset:y_off atIndex:1];
        NcvCntP p{cnt};
        [ce setBytes:&p length:sizeof(p) atIndex:2];
        [ce dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];
    }

    static bool wait_cb(id<MTLCommandBuffer> cb, std::string& err) {
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError* ne = [cb error];
            err = std::string("Metal vision GPU error: ") + (ne ? [[ne localizedDescription] UTF8String] : "unknown");
            return false;
        }
        return true;
    }

    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err,
                const std::function<bool()>& cancel_fn = {}) {
        err.clear();
        if (!wbuf || !wscr) {
            err = "Metal vision encoder not loaded";
            return false;
        }
        if (h <= 0 || w <= 0 || (h % 28) != 0 || (w % 28) != 0) {
            err = "image size must be a positive multiple of 28 (got " + std::to_string(w) + "x" + std::to_string(h) + ")";
            return false;
        }
        if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }

        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const float eps = 1e-5f;
        const float scale = 1.0f / std::sqrt(128.0f);
        const bool is_m1 = [dev supportsFamily:MTLGPUFamilyApple7] && ![dev supportsFamily:MTLGPUFamilyApple8];
        const size_t sp_max = is_m1 ? (256ull << 20) : (640ull << 20);
        const size_t nn = size_t(n) * size_t(n);
        int hc = int(std::max<size_t>(1u, std::min<size_t>(16u, sp_max / std::max<size_t>(1u, nn * 8u))));
        while (hc > 1 && (16 % hc) != 0) --hc;
        int rc = hc > 1 ? n : int(std::min<size_t>(size_t(n), std::max<size_t>(256u, (sp_max / std::max<size_t>(1u, size_t(n) * 8u)) / 256u * 256u)));

        size_t sn = 0, sn_stride = 0, off = 0;
        size_t o_img = 0, o_pt = 0, o_hid = 0, o_xn = 0, o_q = 0, o_k = 0, o_v = 0, o_ao = 0, o_s = 0, o_p = 0;
        size_t o_a = 0, o_b = 0, o_unf = 0, o_mg = 0, o_ai = 0, o_yo = 0, o_ob = 0;
        const size_t nd = size_t(n) * D * 4u, nf = size_t(n) * FF * 4u;

        auto compute_layout = [&](int cur_hc, int cur_rc) {
            sn = size_t(n) * size_t(cur_rc);
            sn_stride = (sn + 63u) & ~size_t(63u);  // 256-byte alignment per head slice
            off = 0;
            auto take = [&](size_t b) {
                size_t o = off;
                off += (b + 255u) & ~size_t(255u);
                return o;
            };
            o_img = take(size_t(3) * h * w * 4u);
            o_pt  = take(size_t(n) * 588u * 4u);
            o_hid = take(nd);
            o_xn  = take(nd);
            o_q   = take(nd);
            const size_t shared = off;
            o_k   = take(nd);
            o_v   = take(nd);
            o_ao  = take(nd);
            o_s   = take(sn_stride * size_t(cur_hc) * 4u);
            o_p   = take(sn_stride * size_t(cur_hc) * 4u);
            const size_t attn_end = off;
            off = shared;
            o_a   = take(nf);
            o_b   = take(nf);
            const size_t ffn_end = off;
            off = shared;
            o_unf = take(size_t(nt) * 4u * D * 4u);
            o_mg  = take(size_t(nt) * D * 4u);
            o_ai  = take(size_t(nt) * 3072u * 4u);
            o_yo  = take(size_t(nt) * 3072u * 4u);
            o_ob  = take(size_t(nt) * 3072u * 2u);
            off = std::max(off, std::max(attn_end, ffn_end)) + 8192u;  // +8 KiB MPS tail slack for head 15 strided rowBytes
        };

        compute_layout(hc, rc);
        if (off > act_bytes || !act) {
            release_act();
            id<MTLBuffer> ab = alloc_buf(off);
            while (!ab && (hc > 1 || rc > 256)) {
                if (hc > 1) {
                    hc /= 2;
                    while (hc > 1 && (16 % hc) != 0) --hc;
                } else {
                    rc = std::max(256, (rc / 2) & ~255);
                }
                compute_layout(hc, rc);
                ab = alloc_buf(off);
            }
            if (!ab) {
                err = "Metal out of memory allocating vision activations (" + std::to_string(off >> 20) + " MiB)";
                return false;
            }
            act = ab;
            act_bytes = off;
        }

        auto t_ms = []() {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const double t0 = t_ms();

        // Stage 0: upload RGB CHW float image -> im2col -> patch_conv -> ln_pre
        memcpy((uint8_t*)[act contents] + o_img, chw, size_t(3) * h * w * 4u);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:get_pso("ncv_im2col")];
                [ce setBuffer:act offset:o_img atIndex:0];
                [ce setBuffer:act offset:o_pt atIndex:1];
                NcvIm2colP p{uint32_t(h), uint32_t(w), uint32_t(wp), uint32_t(n)};
                [ce setBytes:&p length:sizeof(p) atIndex:2];
                [ce dispatchThreadgroups:MTLSizeMake(uint32_t(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [ce endEncoding];
            }
            encode_blinear(cb, patch, o_pt, uint32_t(n), 588u, o_a);
            encode_rmsnorm(cb, o_a, ln_pre, uint32_t(n), uint32_t(D), eps, o_hid);
            if (!wait_cb(cb, err)) return false;
        }
        const double t1 = t_ms();

        // Stage 1: 30 Pixtral ViT layers (per-layer CB commit for clean cancellation & watchdog safety)
        const uint32_t cnt_nd = uint32_t(size_t(n) * D);
        const uint32_t cnt_nf = uint32_t(size_t(n) * FF);
        for (const Layer& L : layers) {
            if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                encode_rmsnorm(cb, o_hid, L.attn_norm, uint32_t(n), uint32_t(D), eps, o_xn);
                encode_qlinear(cb, L.wq, o_xn, uint32_t(n), o_q);
                encode_qlinear(cb, L.wk, o_xn, uint32_t(n), o_k);
                encode_qlinear(cb, L.wv, o_xn, uint32_t(n), o_v);
                {
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:get_pso("ncv_rope2d")];
                    NcvRopeP p{uint32_t(n), uint32_t(wp)};
                    const size_t nthr = size_t(n) * 1024u;
                    [ce setBuffer:act offset:o_q atIndex:0];
                    [ce setBuffer:wbuf offset:d_fr atIndex:1];
                    [ce setBytes:&p length:sizeof(p) atIndex:2];
                    [ce dispatchThreads:MTLSizeMake(nthr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [ce setBuffer:act offset:o_k atIndex:0];
                    [ce dispatchThreads:MTLSizeMake(nthr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [ce endEncoding];
                }
                for (int h0 = 0; h0 < 16; h0 += hc) {
                    for (int r0 = 0; r0 < n; r0 += rc) {
                        const uint32_t rows = uint32_t(std::min(rc, n - r0));
                        MPSMatrixMultiplication* mm_qk = get_mm(true, rows, uint32_t(n), 128u);
                        MPSMatrixDescriptor* dQ = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:128 rowBytes:size_t(D) * 4u dataType:MPSDataTypeFloat32];
                        MPSMatrixDescriptor* dK = [MPSMatrixDescriptor matrixDescriptorWithRows:uint32_t(n) columns:128 rowBytes:size_t(D) * 4u dataType:MPSDataTypeFloat32];
                        MPSMatrixDescriptor* dS = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:uint32_t(n) rowBytes:size_t(n) * 4u dataType:MPSDataTypeFloat32];
                        for (int dh = 0; dh < hc; ++dh) {
                            const int hh = h0 + dh;
                            const size_t q_off = o_q + (size_t(r0) * D + size_t(hh) * 128u) * 4u;
                            const size_t k_off = o_k + (size_t(hh) * 128u) * 4u;
                            const size_t s_off = o_s + size_t(dh) * sn_stride * 4u;
                            MPSMatrix* mQ = [[MPSMatrix alloc] initWithBuffer:act offset:q_off descriptor:dQ];
                            MPSMatrix* mK = [[MPSMatrix alloc] initWithBuffer:act offset:k_off descriptor:dK];
                            MPSMatrix* mS = [[MPSMatrix alloc] initWithBuffer:act offset:s_off descriptor:dS];
                            [mm_qk encodeToCommandBuffer:cb leftMatrix:mQ rightMatrix:mK resultMatrix:mS];
                        }
                        {
                            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                            [ce setComputePipelineState:get_pso("ncv_softmax")];
                            [ce setBuffer:act offset:o_s atIndex:0];
                            [ce setBuffer:act offset:o_p atIndex:1];
                            NcvSoftP p{uint32_t(n), rows, uint32_t(sn_stride), scale};
                            [ce setBytes:&p length:sizeof(p) atIndex:2];
                            [ce dispatchThreadgroups:MTLSizeMake(size_t(hc) * size_t(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [ce endEncoding];
                        }
                        MPSMatrixMultiplication* mm_pv = get_mm(false, rows, 128u, uint32_t(n));
                        MPSMatrixDescriptor* dP = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:uint32_t(n) rowBytes:size_t(n) * 4u dataType:MPSDataTypeFloat32];
                        MPSMatrixDescriptor* dV = [MPSMatrixDescriptor matrixDescriptorWithRows:uint32_t(n) columns:128 rowBytes:size_t(D) * 4u dataType:MPSDataTypeFloat32];
                        MPSMatrixDescriptor* dO = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:128 rowBytes:size_t(D) * 4u dataType:MPSDataTypeFloat32];
                        for (int dh = 0; dh < hc; ++dh) {
                            const int hh = h0 + dh;
                            const size_t p_off = o_p + size_t(dh) * sn_stride * 4u;
                            const size_t v_off = o_v + (size_t(hh) * 128u) * 4u;
                            const size_t o_off = o_ao + (size_t(r0) * D + size_t(hh) * 128u) * 4u;
                            MPSMatrix* mP = [[MPSMatrix alloc] initWithBuffer:act offset:p_off descriptor:dP];
                            MPSMatrix* mV = [[MPSMatrix alloc] initWithBuffer:act offset:v_off descriptor:dV];
                            MPSMatrix* mO = [[MPSMatrix alloc] initWithBuffer:act offset:o_off descriptor:dO];
                            [mm_pv encodeToCommandBuffer:cb leftMatrix:mP rightMatrix:mV resultMatrix:mO];
                        }
                    }
                }
                encode_qlinear(cb, L.wo, o_ao, uint32_t(n), o_q);
                encode_add(cb, o_hid, o_q, cnt_nd);
                encode_rmsnorm(cb, o_hid, L.ffn_norm, uint32_t(n), uint32_t(D), eps, o_xn);
                encode_qlinear(cb, L.w1, o_xn, uint32_t(n), o_a);
                encode_qlinear(cb, L.w3, o_xn, uint32_t(n), o_b);
                {
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:get_pso("ncv_swiglu")];
                    [ce setBuffer:act offset:o_a atIndex:0];
                    [ce setBuffer:act offset:o_b atIndex:1];
                    NcvCntP p{cnt_nf};
                    [ce setBytes:&p length:sizeof(p) atIndex:2];
                    [ce dispatchThreads:MTLSizeMake(cnt_nf, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [ce endEncoding];
                }
                encode_qlinear(cb, L.w2, o_a, uint32_t(n), o_q);
                encode_add(cb, o_hid, o_q, cnt_nd);
                if (!wait_cb(cb, err)) return false;
            }
        }
        const double t2 = t_ms();
        if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }

        // Stage 2: pre_mm norm -> 2x2 unfold -> merger -> w_in -> GELU -> w_out -> BF16
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode_rmsnorm(cb, o_hid, pre_mm, uint32_t(n), uint32_t(D), eps, o_xn);
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:get_pso("ncv_unfold")];
                [ce setBuffer:act offset:o_xn atIndex:0];
                [ce setBuffer:act offset:o_unf atIndex:1];
                NcvUnfoldP p{uint32_t(wp), uint32_t(gw), uint32_t(D)};
                [ce setBytes:&p length:sizeof(p) atIndex:2];
                [ce dispatchThreadgroups:MTLSizeMake(uint32_t(nt), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [ce endEncoding];
            }
            encode_blinear(cb, merger, o_unf, uint32_t(nt), 8192u, o_mg);
            encode_blinear(cb, w_in,   o_mg,  uint32_t(nt), 2048u, o_ai);
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:get_pso("ncv_gelu")];
                [ce setBuffer:act offset:o_ai atIndex:0];
                NcvCntP p{uint32_t(size_t(nt) * 3072u)};
                [ce setBytes:&p length:sizeof(p) atIndex:1];
                [ce dispatchThreads:MTLSizeMake(p.cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [ce endEncoding];
            }
            encode_blinear(cb, w_out, o_ai, uint32_t(nt), 3072u, o_yo);
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:get_pso("ncv_f32_to_bf16")];
                [ce setBuffer:act offset:o_yo atIndex:0];
                [ce setBuffer:act offset:o_ob atIndex:1];
                NcvCntP p{uint32_t(size_t(nt) * 3072u)};
                [ce setBytes:&p length:sizeof(p) atIndex:2];
                [ce dispatchThreads:MTLSizeMake(p.cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [ce endEncoding];
            }
            if (!wait_cb(cb, err)) return false;
        }

        out.resize(size_t(nt) * 3072u);
        memcpy(out.data(), (const uint8_t*)[act contents] + o_ob, out.size() * sizeof(uint16_t));
        const double t3 = t_ms();
        ms[0] = t1 - t0;
        ms[1] = t2 - t1;
        ms[2] = t3 - t2;
        ms[3] = t3 - t0;
        return true;
    }
};
