// src/museglimmer/muse_ref.cu - the Muse Glimmer 30B / 1.5-30B reference path (GGUF architecture muse-glimmer),
// exactness first.  One GPU, the whole model resident in VRAM (UD-IQ4_XS: 15.22 GB), one token at a time (the
// prompt too), fp32 activations, every weight read in its GGUF form.  Checked against llama.cpp
// (src/models/muse-glimmer.cpp): greedy tokens.  The load and the forward live in muse_impl.cuh, shared with the
// serve engine (muse_engine.cu).
//
// The forward pass, as llama.cpp builds it:
//   x = token_embd[tok]; x = rms(x) (no weight, eps rms_eps)
//   per layer l < 52:  h = rms(x) * attn_norm
//       q = W_q h, k = W_k h, v = W_v h (32 Q heads / 2 KV heads x 128)
//       q = rms_per_head(q) * q_norm, k = rms_per_head(k) * k_norm   (weights absorb qk_scale_factor at conversion)
//       sliding_window_pattern true: NORM RoPE over 128 dims (theta 500000) and a 2048-token window
//       sliding_window_pattern false: full attention, NO rotary encoding (NoPE)
//       a = softmax(q k^T / sqrt(128)) v;  a *= sigmoid(W_gate h);  y = W_o a
//       x += rms(y, eps 1e-8) * post_attention_norm
//       h2 = rms(x) * ffn_norm;  f = W_down( silu(W_gate_ff h2) * W_up h2 );  x += rms(f, eps 1e-8) * post_ffw_norm
//   logits = W_output (rms(x) * output_norm) * logit_scale;  logits = 20 * tanh(logits / 20)
//
// Usage: strata-muse-ref --model Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf --tokens 1,2,3 [--n 64] [--ctx 4096]
#include "muse_impl.cuh"

namespace strata::museglimmer {

int ref_main(int argc, char** argv) {
    std::string model_path, tokens_s;
    int n = 32, ctx = 4096;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "muse-ref: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model" || a == "--native") model_path = next();
        else if (a == "--tokens") tokens_s = next();
        else if (a == "--n") n = std::atoi(next());
        else if (a == "--ctx") ctx = std::atoi(next());
        else if (a == "--dump-logits") {
            std::fprintf(stderr, "muse-ref: --dump-logits is not implemented by the reference path\n");
            return 2;
        }
        else {
            std::fprintf(stderr, "muse-ref: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: strata-muse-ref --model FILE [--tokens IDS] [--n N] [--ctx N]\n");
        return 2;
    }
    Model m;
    std::string err;
    g_iq4rp = 1;   // the same row-split layout the serve engine ships; MUSE_IQ4_SPLIT=0 compares the GGUF layout
    if (const char* e = std::getenv("MUSE_IQ4_SPLIT")) g_iq4rp = *e && *e != '0';
    if (const char* d = std::getenv("MUSE_DUMP"); d && std::string(d) == "1") g_dump = 1;
    bool loaded = false;
    try {
        loaded = load(model_path, m, err);
    } catch (const std::exception& e) {
        err = e.what();
    }
    if (!loaded) {
        std::fprintf(stderr, "muse-ref: %s\n", err.c_str());
        return 1;
    }
    int dev = 0;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::fprintf(stderr, "muse-ref: %s, %.1f GiB free of %.1f GiB\n", prop.name, (double) free_b / (1 << 30),
                 (double) total_b / (1 << 30));
    State s;
    s.ctx = std::min(ctx, 65536);
    if (ctx > s.ctx) std::fprintf(stderr, "muse-ref: --ctx %d exceeds the reference cap; using %d positions\n", ctx, s.ctx);
    init_state(m, s);
    std::vector<int> ids = parse_ids(tokens_s);
    if (ids.empty()) {
        std::fprintf(stderr, "muse-ref: --tokens or --ids-file needs at least one id\n");
        return 2;
    }
    for (int id : ids)
        if (id < 0 || id >= m.n_vocab) {
            std::fprintf(stderr, "muse-ref: token %d is outside the vocabulary (%d)\n", id, (int) m.n_vocab);
            return 2;
        }
    size_t fed = 0;
    while (fed < ids.size() && s.pos < s.ctx) forward(m, s, ids[fed++]);
    if (fed < ids.size())
        std::fprintf(stderr, "muse-ref: prompt truncated to %zu of %zu tokens by --ctx %d\n", fed, ids.size(), s.ctx);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> gen;
    for (int g = 0; g < n && s.pos < s.ctx; ++g) {
        std::vector<float> logits((size_t) m.n_vocab);
        CK(cudaMemcpy(logits.data(), s.logits, logits.size() * 4, cudaMemcpyDeviceToHost));
        if (g == 0) {
            std::vector<int> top(m.n_vocab);
            for (int i = 0; i < m.n_vocab; ++i) top[i] = i;
            std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            std::fprintf(stderr, "muse-ref: top5:");
            for (int i = 0; i < 5; ++i) std::fprintf(stderr, " %d=%.4f", top[i], logits[top[i]]);
            std::fprintf(stderr, "\n");
        }
        const int best = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        gen.push_back(best);
        forward(m, s, best);
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n%.2f t/s (%zu tokens)\n", (double) gen.size() / secs, gen.size());
    return 0;
}

}  // namespace strata::museglimmer
