# Sources of the Qwen4 token mixers: the Flash-Next kernels (compiled at the q4_lite geometry) + q4_gdn / q4_attn.  Included by q4lite/CMakeLists.txt and attn_tests/CMakeLists.txt.
# Needs `engine_root` (the engine/ directory).  Sets Q4_MIXER_KERNELS (kernel sources), Q4_MIXER_FASTMATH (the files the engine builds with --use_fast_math)
# and Q4_MIXER_DEFS (compile definitions: the q/k head pairing of the HF checkpoint order).
set(_kc ${engine_root}/src/kernels/cuda)
set(Q4_MIXER_KERNELS
  ${_kc}/qsa.cu ${_kc}/qsa_decode_attn.cu ${_kc}/qsa_prompt_attn.cu ${_kc}/qsa_select.cu ${_kc}/qsa_pattn.cu
  ${_kc}/fused_gdn.cu ${_kc}/verify_kernels.cu ${_kc}/route_and_plan_q4.cu ${_kc}/rope.cu ${_kc}/kv_q8.cu ${_kc}/kv_q4.cu ${_kc}/kv_stream.cu
  ${_kc}/native_rope.cu ${_kc}/native_qsa.cu ${_kc}/native_qsa_indexer.cu ${_kc}/native_qsa_score.cu
  ${engine_root}/src/prefill/gdn_chunk.cu
  ${engine_root}/src/q4lite/q4_gdn.cu ${engine_root}/src/q4lite/q4_gdn_tc.cu ${engine_root}/src/q4lite/q4_gdn_wmma.cu ${engine_root}/src/q4lite/q4_attn.cu)
set(Q4_MIXER_FASTMATH ${_kc}/route_and_plan_q4.cu ${_kc}/native_rope.cu ${_kc}/native_qsa.cu ${_kc}/native_qsa_indexer.cu ${_kc}/native_qsa_score.cu)
set(Q4_MIXER_DEFS STRATA_GDN_PAIR_GROUPED=1 STRATA_VERIFY_MAX_T=16)
