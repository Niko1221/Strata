#pragma once

#if defined(STRATA_HAS_KV_EXT)
#include "strata/kernels/kv_ext.hpp"
#include "strata/kernels/kv_kvarn_stream.hpp"
#include "strata/kernels/qsa.hpp"

namespace strata::kernels {

struct KvExtAttnCounters {
    uint64_t simt;
    uint64_t tensor_core;
};

/// Diagnostic counters on the current device. Reset and read synchronize it.
void kv_ext_attn_counters_reset();
KvExtAttnCounters kv_ext_attn_counters_read();

/// Floats of split-K scratch per query, for the given selection capacity and number of Q heads.
uint64_t qsa_ext_decode_attn_scratch_floats(int cap, int n_head);

/// Device-bound extended KV. Batch scratch must hold the per-query size above times n_q.
/// SIMT consumes reconstructed KVarN values in FP32, including finite values outside FP16 range.
/// Output is in the active V basis, with inverse rotation and gating left to the caller.
/// Pass the host mirror's format to select a specialized kernel. Omitting it
/// retains device-bound dispatch for KVarN4 and standard Precision Tail.
void qsa_ext_decode_step(const float* q, const KvExtQuerySrc* d_src, const int32_t* idx,
                         int64_t cap, const QsaShapes& s, float* out, float* scratch, void* stream,
                         KvExtFormat format = KvExtFormat::Fp16);
void qsa_ext_decode_batch(const float* q, const KvExtQuerySrc* d_src, const int32_t* idx,
                          int64_t cap, const QsaShapes& s, float* out, float* scratch, int64_t n_q,
                          void* stream, KvExtFormat format = KvExtFormat::Fp16, bool compact = false,
                          const KvarnCache* cache = nullptr);

enum class KvExtPromptResult { Launched, Disabled, Unsupported, Error };

/// Launch single-query FP16 MMA attention per tile on SM80 or newer.
/// Disabled and Unsupported permit SIMT fallback. An error can follow a partial launch.
/// A launched MMA kernel marks sticky NonFinite and clears the entire output if
/// narrowing to FP16 produces Inf or NaN. Never clamp or retry a failed append.
KvExtPromptResult qsa_ext_prompt_batch(const float* q, const KvExtQuerySrc* d_src, const int32_t* idx,
                                       int64_t cap, const QsaShapes& s, float* out, int64_t n_q, void* stream,
                                       KvExtFormat format = KvExtFormat::Fp16, const KvarnCache* cache = nullptr);

}  // namespace strata::kernels
#endif
