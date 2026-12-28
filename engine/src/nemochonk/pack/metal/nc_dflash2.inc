struct DfMat { uint64_t off = 0; uint32_t rows = 0, cols = 0; };
struct Dflash2 {
    static constexpr uint32_t kSpan = 4096, kRing = 4160, kAbsorb = 512, kHead = 65536, kChunk = 2048, kMaxDrafts = 7, kKeysPerSplit = 256;
    static constexpr uint32_t kGram = 3, kMinMatch = 6, kMaxMatch = 32;
    static constexpr double kForget = 0.97;
    bool ok = false;
    uint32_t layers = 0, heads = 0, kv_heads = 0, ff = 0, block = 0, taps = 0, groups = 0, rank = 0, from = 0, to = 0;
    int32_t mask = 0;
    float eps = 1e-6f, theta = 1e4f;
    std::vector<int> target_blocks;
    std::vector<bool> rope;
    std::vector<DfMat> fc;
    struct Layer { DfMat q, k, v, o, gate, up, down, ac, mc; uint64_t n1 = 0, n2 = 0, qn = 0, kn = 0, ab = 0, mb = 0; };
    std::vector<Layer> l;
    DfMat hproj, head;
    uint64_t hidden_norm = 0, norm = 0;
    id<MTLBuffer> w = nil, A = nil, B = nil, ctx = nil, hn = nil, ids = nil, st = nil, resid = nil, x = nil, xc = nil, y = nil, dyn = nil,
                  q = nil, qn = nil, k = nil, v = nil, g = nil, u = nil, acc = nil, ml = nil, logits = nil, pv = nil, pi = nil, tv = nil, ti = nil, h = nil, prob = nil;
    std::vector<id<MTLBuffer>> kr, vr;
    std::vector<int32_t> hist;
    std::unordered_map<uint64_t, uint32_t> grams;
    uint32_t indexed = 0;
    double n = 0, sk = 0, skk = 0, sv = 0, skv = 0, tok = 0, ms = 0, copy_hit = 1, copy_try = 1;
    bool last_copy = false;
};
Dflash2 df;

bool load_dflash2(const std::string& dir, std::string& err) {
    const double t0 = now_s();
    if (!is_gguf) { err = "--dflash2 needs a GGUF model"; return false; }
    auto json = [](NSData* d) -> NSDictionary* {
        id o = d ? [NSJSONSerialization JSONObjectWithData:d options:0 error:nil] : nil;
        return [o isKindOfClass:[NSDictionary class]] ? o : nil;
    };
    NSString* base = [NSString stringWithUTF8String:dir.c_str()];
    NSDictionary* cfg = json([NSData dataWithContentsOfFile:[base stringByAppendingPathComponent:@"config.json"]]);
    NSDictionary* dc = cfg[@"dflash_config"];
    if (![cfg[@"architectures"] isKindOfClass:[NSArray class]] || ![cfg[@"architectures"] containsObject:@"DFlash2DraftModel"] ||
        ![dc isKindOfClass:[NSDictionary class]] || ![dc[@"tap_mode"] isEqual:@"block_readout"]) {
        err = "not a DFlash2DraftModel folder with tap_mode block_readout: " + dir; return false;
    }
    auto num = [](NSDictionary* d, NSString* k) -> double { return [d[k] isKindOfClass:[NSNumber class]] ? [d[k] doubleValue] : 0.0; };
    df.layers = uint32_t(num(cfg, @"num_hidden_layers")); df.heads = uint32_t(num(cfg, @"num_attention_heads"));
    df.kv_heads = uint32_t(num(cfg, @"num_key_value_heads")); df.ff = uint32_t(num(cfg, @"intermediate_size"));
    df.eps = float(num(cfg, @"rms_norm_eps")); df.theta = float(num(cfg, @"rope_theta"));
    df.block = uint32_t(num(dc, @"block_size")); df.taps = uint32_t(num(dc, @"conv_kernel_size"));
    df.rank = uint32_t(num(dc, @"selector_rank")); df.mask = int32_t(num(dc, @"mask_token_id"));
    const uint32_t gsize = uint32_t(num(dc, @"conv_group_size"));
    for (NSNumber* n in dc[@"target_layer_ids"]) df.target_blocks.push_back([n intValue]);
    df.rope.assign(df.layers, true);
    for (NSNumber* n in cfg[@"no_rope_layers"]) if ([n unsignedIntValue] < df.layers) df.rope[[n unsignedIntValue]] = false;
    if (num(cfg, @"hidden_size") != 3072 || num(cfg, @"head_dim") != 128 || num(cfg, @"vocab_size") != 262144 || num(dc, @"selector_top_k") != 32 ||
        df.layers == 0 || df.kv_heads == 0 || df.heads != 3u * df.kv_heads || df.block < 8 || df.block > 16 || df.taps == 0 || df.taps > df.block ||
        gsize == 0 || df.ff == 0 || df.ff % 128 != 0 || df.heads * 128 % 64 != 0 || (2 * df.taps * (3072 / gsize)) % 64 != 0 || gsize % 4 != 0 || 3072 % gsize != 0 || df.rank != 256 || df.target_blocks.empty() || df.eps <= 0 || df.theta <= 0) {
        err = "this DFlash2 shape is not supported: " + dir; return false;
    }
    for (int b : df.target_blocks) if (b < 0 || b >= int(lids.size())) { err = "the DFlash2 drafter was made for another model"; return false; }
    df.groups = 3072 / gsize;

    NSData* file = [NSData dataWithContentsOfFile:[base stringByAppendingPathComponent:@"model.safetensors"] options:NSDataReadingMappedAlways error:nil];
    const uint8_t* f = (const uint8_t*)[file bytes];
    const uint64_t flen = [file length], hlen = flen > 8 ? rd64_le(f) : 0;
    if (hlen == 0 || hlen > flen - 8) { err = "cannot read model.safetensors in " + dir; return false; }
    NSDictionary* head = json([file subdataWithRange:NSMakeRange(8, hlen)]);
    auto find = [&](const std::string& n, uint64_t count) -> const uint16_t* {
        NSDictionary* t = head[[NSString stringWithUTF8String:n.c_str()]];
        NSArray* o = t[@"data_offsets"];
        if (![t[@"dtype"] isEqual:@"BF16"] || [o count] != 2) { err = "DFlash2 tensor missing or not BF16: " + n; return nullptr; }
        const uint64_t a = [o[0] unsignedLongLongValue], b = [o[1] unsignedLongLongValue];
        if (b < a || b - a != count * 2 || b > flen - 8 - hlen) { err = "DFlash2 tensor has another size: " + n; return nullptr; }
        return (const uint16_t*)(f + 8 + hlen + a);
    };
    struct Mat { const uint16_t* src; uint32_t rows, cols, stride; uint64_t off; };
    std::vector<Mat> mats;
    std::vector<std::pair<const uint16_t*, std::pair<uint64_t, uint64_t>>> vecs;
    uint64_t cur = 0;
    constexpr uint64_t kTile = 64 * 2 + 64 * 128;
    auto mat = [&](const uint16_t* src, uint32_t rows, uint32_t cols, uint32_t stride) {
        const DfMat t{cur, rows, cols};
        mats.push_back({src, rows, cols, stride, cur});
        cur += uint64_t(rows / 64) * (cols / 128) * kTile;
        return t;
    };
    auto linear = [&](const std::string& n, uint32_t rows, uint32_t cols, DfMat& t) {
        const uint16_t* s = find(n + ".weight", uint64_t(rows) * cols);
        if (s) t = mat(s, rows, cols, cols);
        return s != nullptr;
    };
    auto vec = [&](const std::string& n, uint64_t count, uint64_t& off) {
        const uint16_t* s = find(n, count);
        off = cur;
        if (s) vecs.push_back({s, {count, cur}});
        cur = (cur + count * 4 + 63) & ~63ull;
        return s != nullptr;
    };
    const uint32_t nt = uint32_t(df.target_blocks.size()), qw = df.heads * 128, kw = df.kv_heads * 128, dw = 2 * df.taps * df.groups;
    const uint16_t* fcw = find("fc.weight", 3072ull * 3072ull * nt);
    if (!fcw) return false;
    for (uint32_t i = 0; i < nt; ++i) df.fc.push_back(mat(fcw + size_t(i) * 3072, 3072, 3072, 3072 * nt));
    bool good = linear("candidate_selector.hidden_projection", df.rank, 3072, df.hproj) && vec("hidden_norm.weight", 3072, df.hidden_norm) && vec("norm.weight", 3072, df.norm);
    df.l.resize(df.layers);
    for (uint32_t i = 0; good && i < df.layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        Dflash2::Layer& L = df.l[i];
        good = linear(p + "self_attn.q_proj", qw, 3072, L.q) && linear(p + "self_attn.k_proj", kw, 3072, L.k) && linear(p + "self_attn.v_proj", kw, 3072, L.v) &&
               linear(p + "self_attn.o_proj", 3072, qw, L.o) && linear(p + "mlp.gate_proj", df.ff, 3072, L.gate) && linear(p + "mlp.up_proj", df.ff, 3072, L.up) &&
               linear(p + "mlp.down_proj", 3072, df.ff, L.down) && linear(p + "attention_conv.kernel_projection", dw, 3072, L.ac) &&
               linear(p + "mlp_conv.kernel_projection", dw, 3072, L.mc) && vec(p + "input_layernorm.weight", 3072, L.n1) &&
               vec(p + "post_attention_layernorm.weight", 3072, L.n2) && vec(p + "self_attn.q_norm.weight", 128, L.qn) && vec(p + "self_attn.k_norm.weight", 128, L.kn) &&
               vec(p + "attention_conv.base_kernel", 2ull * df.taps * 3072, L.ab) && vec(p + "mlp_conv.base_kernel", 2ull * df.taps * 3072, L.mb);
    }
    const Tensor& lm = T_("output.weight");
    if (lm.code != MC_BF16) { err = "--dflash2 needs a model with a bf16 output head"; return false; }
    df.head = mat((const uint16_t*)((const uint8_t*)[sec1 contents] + lm.off), Dflash2::kHead, 3072, 3072);
    const uint16_t* a = good ? find("candidate_selector.predecessor_codebook", 262144ull * df.rank) : nullptr;
    const uint16_t* b = a ? find("candidate_selector.successor_codebook", 262144ull * df.rank) : nullptr;
    if (!b) return false;

    df.w = nb(cur);
    df.A = nb(262144ull * df.rank * 2);
    df.B = nb(262144ull * df.rank * 2);
    if (!df.w || !df.A || !df.B) { err = "no memory for the DFlash2 drafter"; return false; }
    memcpy([df.A contents], a, [df.A length]);
    memcpy([df.B contents], b, [df.B length]);
    uint8_t* w = (uint8_t*)[df.w contents];
    auto f32 = [](uint16_t h) { const uint32_t u = uint32_t(h) << 16; float x; memcpy(&x, &u, 4); return x; };
    for (const auto& s : vecs) for (uint64_t i = 0; i < s.second.first; ++i) ((float*)(w + s.second.second))[i] = f32(s.first[i]);
    for (const Mat& m : mats) {
        const Mat* mp = &m;
        dispatch_apply(m.rows / 64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
            for (uint32_t kb = 0; kb < mp->cols / 128; ++kb) {
                uint8_t* o = w + mp->off + (t * (mp->cols / 128) + kb) * kTile;
                for (uint32_t r = 0; r < 64; ++r) {
                    const uint16_t* s = mp->src + (t * 64 + r) * mp->stride + kb * 128;
                    float big = 0.0f;
                    for (int j = 0; j < 128; ++j) big = std::max(big, std::fabs(f32(s[j])));
                    const __fp16 sc = __fp16(big / 127.0f * 128.0f);
                    memcpy(o + r * 2, &sc, 2);
                    for (int j = 0; j < 128; ++j)
                        o[128 + j * 64 + r] = uint8_t(int8_t(sc > 0 ? std::max(-127.0f, std::min(127.0f, std::nearbyint(f32(s[j]) * 128.0f / float(sc)))) : 0.0f));
                }
            }
        });
    }
    const size_t R = df.block, C = Dflash2::kAbsorb, S = Dflash2::kRing / Dflash2::kKeysPerSplit + 1, chunks = Dflash2::kHead / Dflash2::kChunk;
    df.ctx = nb(size_t(TMAX) * 3072 * 4); df.hn = nb(C * 3072 * 4); df.k = nb(C * kw * 4); df.v = nb(C * kw * 4);
    df.ids = nb(R * 4); df.st = nb(R * 9216 * 4); df.prob = nb(R * 4);
    df.resid = nb(R * 3072 * 4); df.x = nb(R * 3072 * 4); df.xc = nb(R * 3072 * 4); df.y = nb(R * 3072 * 4); df.dyn = nb(R * dw * 4);
    df.q = nb(R * qw * 4); df.qn = nb(R * qw * 4); df.g = nb(R * df.ff * 4); df.u = nb(R * df.ff * 4);
    df.acc = nb(R * df.heads * S * 128 * 4); df.ml = nb(R * df.heads * S * 2 * 4);
    df.logits = nb(R * Dflash2::kHead * 4); df.pv = nb(R * chunks * 32 * 4); df.pi = nb(R * chunks * 32 * 4);
    df.tv = nb(R * 32 * 4); df.ti = nb(R * 32 * 4); df.h = nb(R * df.rank * 4);
    for (uint32_t i = 0; i < df.layers; ++i) { df.kr.push_back(nb(size_t(Dflash2::kRing) * kw * 2)); df.vr.push_back(nb(size_t(Dflash2::kRing) * kw * 2)); }
    alloc_history();
    if (!df.ctx || !df.logits || !df.vr.back() || !RHIST) { err = "no memory for the DFlash2 drafter"; return false; }
    if (resset) { [resset commit]; [resset requestResidency]; }
    df.ok = true;
    fprintf(stderr, "[metal] DFlash2 drafter loaded: %u layers, block %u, %.2f GiB in %.2fs\n", df.layers, df.block,
            double(cur + [df.A length] + [df.B length]) / double(1ull << 30), now_s() - t0);
    return true;
}

void df_bind(const char* kernel, std::initializer_list<std::pair<id<MTLBuffer>, size_t>> bufs) {
    PSO_SET(kernel);
    NSUInteger i = 0;
    for (const auto& b : bufs) [E setBuffer:b.first offset:b.second atIndex:i++];
}

void df_norm(id<MTLBuffer> in, size_t in_off, uint64_t weight, id<MTLBuffer> out, uint32_t T) {
    df_bind("nc_rmsnorm", {{in, in_off}, {df.w, weight}, {out, 0}});
    set_u32(3072, 3);
    [E setBytes:&df.eps length:4 atIndex:4];
    [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void df_mul(const DfMat& m, id<MTLBuffer> in, id<MTLBuffer> out, uint32_t T, size_t in_off = 0, bool acc = false) {
    const uint32_t bt = T <= 8 ? 8 : 16;
    df_bind(bt == 8 ? "nc_df_mul_8" : "nc_df_mul_16", {{df.w, m.off}, {in, in_off}, {out, 0}});
    struct { uint32_t rows, K, T, acc; } p{m.rows, m.cols, T, acc ? 1u : 0u};
    [E setBytes:&p length:sizeof(p) atIndex:3];
    [E dispatchThreadgroups:MTLSizeMake(m.rows / 64, (T + bt - 1) / bt, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void df_capture(int blk, uint32_t T) {
    if (!df.ok) return;
    for (size_t i = 0; i < df.fc.size(); ++i)
        if (df.target_blocks[i] == blk) df_mul(df.fc[i], X, df.ctx, T, 0, i > 0);
}

struct DfPrepH { uint32_t heads, pos0, ring, rope; float eps, theta; };

void df_write_kv(uint32_t i, uint32_t T, uint32_t pos) {
    df_bind("nc_df_kv", {{df.k, 0}, {df.v, 0}, {df.w, df.l[i].kn}, {df.kr[i], 0}, {df.vr[i], 0}});
    DfPrepH p{df.kv_heads, pos, Dflash2::kRing, df.rope[i] ? 1u : 0u, df.eps, df.theta};
    [E setBytes:&p length:sizeof(p) atIndex:5];
    [E dispatchThreadgroups:MTLSizeMake(df.kv_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void df_rewind(uint32_t pos) {
    df.to = std::min(df.to, pos);
    df.from = std::min(df.from, df.to);
}

void df_overwrite(uint32_t end) {
    if (end > Dflash2::kRing) df.from = std::max(df.from, end - Dflash2::kRing);
}

void df_absorb(uint32_t T, uint32_t pos0) {
    if (!df.ok) return;
    const uint32_t first = pos0 + (T > Dflash2::kSpan ? T - Dflash2::kSpan : 0);
    if (first > df.to) df.from = first;
    df.to = pos0 + T;
    df_overwrite(df.to);
    for (uint32_t r = T > Dflash2::kSpan ? T - Dflash2::kSpan : 0; r < T; r += Dflash2::kAbsorb) {
        const uint32_t n = std::min(Dflash2::kAbsorb, T - r);
        df_norm(df.ctx, size_t(r) * 3072 * 4, df.hidden_norm, df.hn, n);
        for (uint32_t i = 0; i < df.layers; ++i) {
            df_mul(df.l[i].k, df.hn, df.k, n);
            df_mul(df.l[i].v, df.hn, df.v, n);
            df_write_kv(i, n, pos0 + r);
        }
    }
}

void df_conv(id<MTLBuffer> in, uint64_t base, uint32_t side, id<MTLBuffer> out) {
    df_bind("nc_df_conv", {{in, 0}, {df.dyn, 0}, {df.w, base}, {out, 0}});
    struct { uint32_t H, groups, taps, side, add; } p{3072, df.groups, df.taps, side, side};
    [E setBytes:&p length:sizeof(p) atIndex:4];
    [E dispatchThreads:MTLSizeMake(768, df.block, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void df_draft(uint32_t k, uint32_t anchor) {
    const uint32_t R = df.block;
    df_overwrite(anchor + R);
    int32_t* ids = (int32_t*)[df.ids contents];
    ids[0] = ((const int32_t*)[IDS contents])[0];
    for (uint32_t i = 1; i < R; ++i) ids[i] = df.mask;
    df_bind("nc_embed", {{sec1, t_embed.off}, {df.ids, 0}, {df.st, 0}, {E8F, 0}}); set_u32(t_embed.code, 4); set_u32(0, 5);
    [E dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    df_bind("nc_df_pick", {{df.st, 0}, {df.resid, 0}});
    set_u32(768, 2);
    [E dispatchThreads:MTLSizeMake(768, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    struct { uint32_t rows, heads, kv_heads, anchor, lo, hi, ring, span, nsplit; } ap{R, df.heads, df.kv_heads, anchor,
        std::max(df.from, anchor + 1 > Dflash2::kSpan ? anchor + 1 - Dflash2::kSpan : 0), anchor + R, Dflash2::kRing, Dflash2::kSpan, 1};
    ap.nsplit = (ap.hi - ap.lo + Dflash2::kKeysPerSplit - 1) / Dflash2::kKeysPerSplit;
    for (uint32_t i = 0; i < df.layers; ++i) {
        const Dflash2::Layer& L = df.l[i];
        df_norm(df.resid, 0, L.n1, df.x, R); df_mul(L.ac, df.x, df.dyn, R); df_conv(df.x, L.ab, 0, df.xc);
        df_mul(L.q, df.xc, df.q, R); df_mul(L.k, df.xc, df.k, R); df_mul(L.v, df.xc, df.v, R);
        df_write_kv(i, R, anchor);
        df_bind("nc_df_q", {{df.q, 0}, {df.w, L.qn}, {df.qn, 0}});
        DfPrepH qp{df.heads, anchor, Dflash2::kRing, df.rope[i] ? 1u : 0u, df.eps, df.theta};
        [E setBytes:&qp length:sizeof(qp) atIndex:3];
        [E dispatchThreadgroups:MTLSizeMake(df.heads, R, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        df_bind("nc_df_attn_part", {{df.qn, 0}, {df.kr[i], 0}, {df.vr[i], 0}, {df.acc, 0}, {df.ml, 0}});
        [E setBytes:&ap length:sizeof(ap) atIndex:5]; [E dispatchThreadgroups:MTLSizeMake(df.kv_heads, (R + 3) / 4, ap.nsplit) threadsPerThreadgroup:MTLSizeMake(4 * 32 * df.heads / df.kv_heads, 1, 1)];
        df_bind("nc_df_attn_merge", {{df.acc, 0}, {df.ml, 0}, {df.q, 0}});
        [E setBytes:&ap length:sizeof(ap) atIndex:3];
        [E dispatchThreadgroups:MTLSizeMake(df.heads, R, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        df_mul(L.o, df.q, df.y, R); df_conv(df.y, L.ab, 1, df.resid);
        df_norm(df.resid, 0, L.n2, df.x, R); df_mul(L.mc, df.x, df.dyn, R); df_conv(df.x, L.mb, 0, df.xc);
        df_mul(L.gate, df.xc, df.g, R); df_mul(L.up, df.xc, df.u, R);
        df_bind("nc_df_swiglu", {{df.g, 0}, {df.u, 0}, {df.g, 0}});
        [E dispatchThreads:MTLSizeMake(size_t(R) * df.ff / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        df_mul(L.down, df.g, df.y, R); df_conv(df.y, L.mb, 1, df.resid);
    }
    df_norm(df.resid, 0, df.norm, df.x, R); df_mul(df.hproj, df.x, df.h, k, 3072 * 4); df_mul(df.head, df.x, df.logits, k, 3072 * 4);
    struct { uint32_t n, chunk, stage; } tp{Dflash2::kHead, Dflash2::kChunk, 0};
    const uint32_t chunks = Dflash2::kHead / Dflash2::kChunk;
    for (tp.stage = 0; tp.stage < 2; ++tp.stage) {
        df_bind("nc_df_topk", {{(tp.stage ? df.pv : df.logits), 0}, {df.pi, 0}, {(tp.stage ? df.tv : df.pv), 0}, {(tp.stage ? df.ti : df.pi), 0}});
        if (tp.stage) tp.n = chunks * 32;
        [E setBytes:&tp length:sizeof(tp) atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(tp.stage ? 1 : chunks, k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    df_bind("nc_df_walk", {{df.tv, 0}, {df.ti, 0}, {df.h, 0}, {df.A, 0}, {df.B, 0}, {IDS, 0}, {df.prob, 0}});
    struct { uint32_t k, rank; } wp{k, df.rank};
    [E setBytes:&wp length:sizeof(wp) atIndex:7];
    [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

void df_catch_up(uint32_t Tc, uint32_t Lm) {
    if (df.ok && Tc > 0) run_cb([&]() { df_absorb(Tc, Lm); });
}

void df_history(const int* ids, uint32_t n) {
    uint32_t same = 0;
    while (same < n && same < df.hist.size() && df.hist[same] == ids[same]) ++same;
    if (same < df.hist.size()) df.grams.clear();
    df.indexed = same < df.hist.size() ? 0 : df.indexed;
    df.hist.assign(ids, ids + n);
}

uint32_t df_copy(uint32_t want, int32_t* out) {
    const auto& h = df.hist;
    const uint32_t len = uint32_t(h.size());
    auto key = [&](uint32_t end) {
        uint64_t k = 0;
        for (uint32_t i = end - Dflash2::kGram; i < end; ++i) k = (k << 20) ^ uint64_t(uint32_t(h[i]));
        return k;
    };
    if (len < Dflash2::kGram + 1) return 0;
    for (df.indexed = std::max(df.indexed, Dflash2::kGram); df.indexed < len; ++df.indexed) df.grams[key(df.indexed)] = df.indexed;
    const auto it = df.grams.find(key(len));
    if (it == df.grams.end()) return 0;
    uint32_t m = 0;
    while (m < Dflash2::kMaxMatch && m < it->second && h[it->second - 1 - m] == h[len - 1 - m]) ++m;
    if (m < Dflash2::kMinMatch || (m < Dflash2::kMaxMatch && df.copy_hit < 0.5 * df.copy_try)) return 0;
    const uint32_t n = std::min(want, len - it->second);
    std::copy_n(h.begin() + it->second, n, out);
    return n;
}

uint32_t df_depth(uint32_t max_k) {
    const double det = df.n * df.skk - df.sk * df.sk;
    const double row_ms = det > 1e-6 ? std::max(0.0, (df.n * df.skv - df.sk * df.sv) / det) : df.sv / std::max(1.0, df.sk + df.n), pace = df.ms > 0 ? df.tok / df.ms : 0.0;
    const float* p = (const float*)[df.prob contents];
    double all = p[0];
    uint32_t k = 1;
    while (k < max_k && (all *= p[k]) >= pace * row_ms) ++k;
    return k;
}

uint32_t df_round(uint32_t Tc, uint32_t Lm, uint32_t pos, uint32_t max_k, bool want_argmax = true) {
    max_k = std::max(1u, std::min(max_k, Dflash2::kMaxDrafts));
    const double t0 = now_s();
    uint32_t k = df_copy(max_k, (int32_t*)[IDS contents] + 1);
    df.last_copy = k > 0;
    run_cb([&]() {
        encode_restore_state();
        df_absorb(Tc, Lm);
        if (!df.last_copy) df_draft(max_k, pos);
    });
    if (!df.last_copy) k = df_depth(max_k);
    const double t1 = now_s();
    run_cb([&]() { encode_verify_batch(k, pos, want_argmax); });
    const double t2 = now_s(), v = (t2 - t1) * 1e3, f = Dflash2::kForget;
    df.n = df.n * f + 1; df.sk = df.sk * f + k; df.skk = df.skk * f + double(k) * k; df.sv = df.sv * f + v; df.skv = df.skv * f + v * k;
    df.ms = df.ms * f + (t2 - t0) * 1e3;
    return k;
}

void df_result(uint32_t accepted, uint32_t k) {
    if (!df.ok) return;
    df.tok = df.tok * Dflash2::kForget + accepted + 1;
    if (df.last_copy) { df.copy_hit = df.copy_hit * Dflash2::kForget + accepted; df.copy_try = df.copy_try * Dflash2::kForget + k; }
}
