// engine/metal/tests/gemma4_oracle.cpp - independent numeric oracle for Gemma 4 26B-A4B-IT.
//
// Uses only the installed Homebrew libllama C API; it never links the Strata
// engine and never starts a Strata server. Used to cross-check the native Metal
// engine's logits on fixed token sequences.
//
// Usage: gemma4-oracle MODEL TOKEN_CSV OUTPUT_F32
//
// Flow: llama_backend_init() -> llama_model_load_from_file -> llama_init_from_model
// (context fits the input, n_gpu_layers = -1 for full Metal offload, F16 KV) ->
// chunked prefill (512 tokens per llama_decode) -> llama_get_logits_ith(ctx, -1) ->
// the last row's n_vocab FP32 logits written little-endian -> free -> exit 0.
//
// Optional: STRATA_ORACLE_DUMP=<dir> dumps named intermediates (inp_scaled,
// attn_norm, Qcur variants, Kcur/Vcur variants, kq_soft_max, kqv,
// attn_post_norm, attn_out, ffn_moe_logits, ffn_moe variants, ffn_post_norm,
// l_out, result_norm, result_output, each suffixed -<layer>) as full raw f32
// files <dir>/<name>.f32 plus a "<dir>/<name>.shape" sidecar (ne0..ne3); the
// comparator extracts the last-token slice from the shapes.
//
// Manual build (libllama is a validation tool here, not a product dependency):
//   clang++ -std=c++20 engine/metal/tests/gemma4_oracle.cpp \
//     $(pkg-config --cflags --libs llama ggml) -o <assets>/gemma4-oracle
#include "llama.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int fail(const std::string &msg) {
    std::fprintf(stderr, "gemma4-oracle: %s\n", msg.c_str());
    return 1;
}

bool parse_tokens(const char *csv, std::vector<llama_token> &out, std::string &err) {
    std::string s(csv ? csv : "");
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        std::string piece = s.substr(i, j - i);
        if (!piece.empty()) {
            char *end = nullptr;
            long v = std::strtol(piece.c_str(), &end, 10);
            if (end == piece.c_str() || *end != '\0' || v < 0) {
                err = std::string("bad token id: ") + piece;
                return false;
            }
            out.push_back((llama_token)v);
        }
        i = j + 1;
    }
    if (out.empty()) err = "empty token list";
    return !out.empty();
}

const char *dump_dir() {
    const char *d = std::getenv("STRATA_ORACLE_DUMP");
    return (d && *d) ? d : nullptr;
}

bool wanted_name(const char *name) {
    if (!name) return false;
    const char *target = std::getenv("STRATA_ORACLE_DUMP_TENSOR");
    if (target && *target) return std::strcmp(name, target) == 0;
    static const char *names[] = {"inp_scaled", "attn_norm", "Qcur", "Kcur", "Vcur",
                                  "kq_soft_max", "kqv", "attn_post_norm", "attn_out",
                                  "ffn_moe_logits", "ffn_moe", "ffn_mlp", "ffn_post_norm",
                                  "l_out", "result_norm", "result_output"};
    for (const char *n : names) if (std::strstr(name, n) != nullptr) return true;
    return false;
}

bool eval_cb(struct ggml_tensor *t, bool ask, void *user_data) {
    (void)user_data;
    if (ask) return true;
    if (!wanted_name(t->name)) return true;
    const char *dir = dump_dir();
    if (!dir) return true;
    float *data = (float *)ggml_get_data(t);
    if (!data) return true;
    // Dump the full tensor plus a shape sidecar; the comparator extracts the
    // last-token slice in Python using the recorded ne0..ne3.
    int64_t n = ggml_nelements(t);
    char safe[256];
    std::snprintf(safe, sizeof(safe), "%s", t->name);
    for (char *c = safe; *c; ++c) if (*c == ' ' || *c == '/') *c = '_';
    char path[4096];
    std::snprintf(path, sizeof(path), "%s/%s.f32", dir, safe);
    std::FILE *f = std::fopen(path, "wb");
    if (f) { std::fwrite(data, sizeof(float), (size_t)n, f); std::fclose(f); }
    std::snprintf(path, sizeof(path), "%s/%s.shape", dir, safe);
    f = std::fopen(path, "w");
    if (f) {
        std::fprintf(f, "%lld %lld %lld %lld\n", (long long)t->ne[0], (long long)t->ne[1],
                     (long long)t->ne[2], (long long)t->ne[3]);
        std::fclose(f);
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: gemma4-oracle MODEL TOKEN_CSV OUTPUT_F32\n");
        return 2;
    }
    const char *model_path = argv[1];
    const char *token_csv = argv[2];
    const char *out_path = argv[3];

    std::vector<llama_token> tokens;
    std::string err;
    if (!parse_tokens(token_csv, tokens, err)) return fail(err);

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = -1;  // whole model on Metal
    llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        llama_backend_free();
        return fail(std::string("cannot load model: ") + model_path);
    }

    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        llama_model_free(model);
        llama_backend_free();
        return fail("model reports no vocabulary");
    }

    uint32_t n_ctx = 1024;
    while (n_ctx < (uint32_t)tokens.size() + 1) n_ctx *= 2;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.type_k = GGML_TYPE_F16;
    cparams.type_v = GGML_TYPE_F16;
    if (dump_dir()) {
        cparams.cb_eval = eval_cb;
        cparams.cb_eval_user_data = nullptr;
    }
    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        llama_backend_free();
        return fail("llama_init_from_model failed");
    }

    // Formal acceptance uses the planned 512-token llama_decode batch.
    // Override only for diagnostics of batch-size-dependent oracle output.
    int32_t kChunk = 512;
    if (const char *c = std::getenv("STRATA_ORACLE_CHUNK")) kChunk = std::atoi(c) > 0 ? std::atoi(c) : 512;
    for (size_t off = 0; off < tokens.size(); off += (size_t)kChunk) {
        int32_t n = (int32_t)(tokens.size() - off > (size_t)kChunk ? (size_t)kChunk : tokens.size() - off);
        llama_batch batch = llama_batch_get_one(tokens.data() + off, n);
        if (llama_decode(ctx, batch) != 0) {
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return fail("llama_decode failed");
        }
    }

    const float *logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return fail("no logits returned");
    }
    std::vector<float> row(logits, logits + n_vocab);

    std::FILE *f = std::fopen(out_path, "wb");
    if (!f) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return fail(std::string("cannot open output: ") + out_path);
    }
    const size_t wrote = std::fwrite(row.data(), sizeof(float), row.size(), f);
    std::fclose(f);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (wrote != row.size()) return fail("short write on output");
    return 0;
}
