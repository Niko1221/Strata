// Strata cleanroom Direct-GGUF + Safetensors loader for strata-dsv41 (DeepSeek-V4.1-Flash-1214).
// Zero ggml dependency; loads single-file or multi-shard GGUF models directly without pack_gguf.py,
// plus native 3-format Engram (official 1214 BF16 safetensors, Q8_0 GGUF, IQ4_NL GGUF, and MXFP8/Q6_K GGUF),
// DSpark-3 GGUF (arch=dflash, MXFP4/BF16/Q8_0), and Vision mmproj GGUF (clip/deepseek41v).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ds4 {

struct DirectTensor {
    std::string dtype;
    int file = -1;
    uint64_t off = 0;
    uint64_t bytes = 0;
    std::vector<int64_t> shape;  // outermost first (row-major [out, in])
};

struct DirectPackData {
    std::string model_dir;
    std::unordered_map<std::string, std::string> kv;
    std::vector<std::string> files;  // absolute paths (or relative to model_dir)
    std::unordered_map<std::string, DirectTensor> tensors;
    int eg_vocab = 0, eg_layers = 0, eg_ngram = 0, eg_heads = 0, eg_hd = 0, eg_pad = 0;
    std::vector<int32_t> eg_map;
    std::vector<int64_t> eg_mult, eg_primes, eg_off;
    bool has_dspark = false;
    bool has_vision = false;
    std::string engram_format;  // "BF16", "Q8_0", "IQ4_NL", "MXFP8", "Q6_K", or ""
};

struct DirectLoadRequest {
    std::string model_path;        // single .gguf file, any shard of a split GGUF, or directory of .gguf shards
    std::string engram_path;       // optional: safetensors dir/file(s), Q8_0 GGUF, IQ4_NL GGUF, or MXFP8 GGUF
    std::string engram_meta_path;  // optional: GGUF carrying Engram hash metadata (if omitted from model shards)
    std::string dspark_path;       // optional: DSpark-3 GGUF (arch=dflash)
    std::string mmproj_path;       // optional: Vision mmproj GGUF (clip.projector_type=deepseek41v)
    bool load_dspark = true;
    bool load_vision = true;
    bool verbose = false;
};

/// Populate DirectPackData directly from GGUF / safetensors files (zero temp files, zero ggml).
bool load_direct_gguf(const DirectLoadRequest& req, DirectPackData& out, std::string& err);

/// Helper: true if path looks like an absolute path on POSIX or Windows.
bool ds4_is_abs_path(const std::string& p);

}  // namespace strata::ds4
