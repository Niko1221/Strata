# Xing4.0-29B-A4B's own CUDA engine and tests.  Self-contained: no `strata/hy4flash_gguf` headers and no
# `strata_hy4_flash*` archives.

if(NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  # Strata's own tensor-core MLA kernel (strata/kernels/mla_latent_attn.hpp) is neutral; add it once even when a
  # build turns off Hy4-Flash and keeps only Xing4.
  get_target_property(_xing4_kernel_sources strata_kernels SOURCES)
  if(NOT "src/kernels/cuda/mla_latent_attn.cu" IN_LIST _xing4_kernel_sources)
    target_sources(strata_kernels PRIVATE src/kernels/cuda/mla_latent_attn.cu)
  endif()
  # The unabsorbed prompt-attention flash kernel (STRATA_XING4_MLA_PRE): Xing4's own, CUDA-only.
  if(NOT "src/kernels/cuda/mla_prefill_unabsorbed.cu" IN_LIST _xing4_kernel_sources)
    target_sources(strata_kernels PRIVATE src/kernels/cuda/mla_prefill_unabsorbed.cu)
  endif()
endif()

# Xing4.0's GPU components.  Kept in a separate archive so Hy4's symbols and link order stay exactly as they were.
add_library(strata_xing4_gguf STATIC src/xing4_gguf/ihc.cu src/xing4_gguf/moe_gpu.cu src/xing4_gguf/layer_gpu.cu
    src/xing4_gguf/head_gpu.cu src/xing4_gguf/forward.cu src/xing4_gguf/mtp.cu src/xing4_gguf/run.cpp src/xing4_gguf/geometry.cpp
    src/xing4_gguf/rope.cpp src/xing4_gguf/mla_gpu.cu src/xing4_gguf/mat.cu src/xing4_gguf/kv_cache.cu
    src/xing4_gguf/sampler.cpp src/xing4_gguf/head.cu
    src/xing4_gguf/own/rms_norm.cu src/xing4_gguf/own/router.cu src/xing4_gguf/own/decode_misc.cu
    src/xing4_gguf/own/decode_mv.cu
    src/xing4_gguf/pgemm/dense_gemm.cu src/xing4_gguf/pgemm/prompt_gemm.cu src/xing4_gguf/prefill_moe.cu)
# Independent of the Hy4-Flash archives: Xing4 carries its own mat/own/kv/sampler/MLA copies, so this archive
# never references `strata/hy4flash_gguf` headers or links `strata_hy4_flash*`.
target_include_directories(strata_xing4_gguf PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/xing4_gguf
                           PRIVATE ${_strata_gpu_include_directories})
target_compile_options(strata_xing4_gguf PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(strata_xing4_gguf PUBLIC strata_kernels strata_warnings CUDA::cudart CUDA::cublas
                      ${_strata_gpu_runtime_target})
# The opt-in device sampler (STRATA_XING4_GPU_SAMPLE=1): CUDA-only, like the rest of this archive.
target_sources(strata_xing4_gguf PRIVATE src/xing4_gguf/gpu_sampler.cu)
target_compile_definitions(strata_xing4_gguf PUBLIC STRATA_XING4_GPU_SAMPLER=1)
target_link_libraries(strata PRIVATE strata_xing4_gguf)

# STRATA_HAVE_XING4_0 also reaches the artifact consumers (native_head / native_dense and the metadata tests): the
# family still does not run on the Flash-Next native routes, but the refusal there must say this build carries Xing4's
# own engine instead of claiming no forward path exists (include/strata/artifact/model_family.hpp).
target_compile_definitions(strata_artifact INTERFACE STRATA_HAVE_XING4_0=1)
target_compile_definitions(strata PRIVATE STRATA_HAVE_XING4_0=1)

if(STRATA_BUILD_TESTS)
  # Xing4's mHC CUDA kernels against their host reference (no model, one small GPU case set).
  add_executable(xing4_ihc_cuda_test tests/xing4_gguf/ihc_test.cu src/xing4_gguf/ihc.cu src/xing4_gguf/hc.cpp)
  target_include_directories(xing4_ihc_cuda_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${_strata_gpu_include_directories})
  target_link_libraries(xing4_ihc_cuda_test PRIVATE strata_xing4_gguf strata_kernels strata_warnings
                        ${_strata_gpu_runtime_target})
  add_test(NAME xing4_ihc_cuda_test COMMAND xing4_ihc_cuda_test)
  # Xing4's standard MoE / dense MLP against the host reference (Q8_0 experts, F32 router).
  add_executable(xing4_moe_gpu_test tests/xing4_gguf/moe_gpu_test.cu src/xing4_gguf/moe.cpp src/xing4_gguf/router.cpp)
  target_include_directories(xing4_moe_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${_strata_gpu_include_directories})
  target_link_libraries(xing4_moe_gpu_test PRIVATE strata_xing4_gguf strata_prefill strata_kernels
                        strata_warnings ${_strata_gpu_runtime_target})
  add_test(NAME xing4_moe_gpu_test COMMAND xing4_moe_gpu_test)
  # Xing4's whole decoder layer on CUDA vs the host composition, including the one-token-at-a-time KV path.
  add_executable(xing4_layer_gpu_test tests/xing4_gguf/layer_gpu_test.cu src/xing4_gguf/layer.cpp
                 src/xing4_gguf/hc.cpp src/xing4_gguf/mla.cpp src/xing4_gguf/moe.cpp src/xing4_gguf/router.cpp)
  target_include_directories(xing4_layer_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${_strata_gpu_include_directories})
  target_link_libraries(xing4_layer_gpu_test PRIVATE strata_xing4_gguf strata_prefill strata_kernels
                        strata_warnings ${_strata_gpu_runtime_target})
  add_test(NAME xing4_layer_gpu_test COMMAND xing4_layer_gpu_test)
  # IQ4_XS rows through the decode matvec, the host dequantiser and the prompt GEMM.
  add_executable(xing4_iq4_xs_test tests/xing4_gguf/iq4_xs_test.cu)
  target_include_directories(xing4_iq4_xs_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${_strata_gpu_include_directories})
  target_link_libraries(xing4_iq4_xs_test PRIVATE strata_xing4_gguf strata_kernels strata_warnings
                        ${_strata_gpu_runtime_target})
  add_test(NAME xing4_iq4_xs_test COMMAND xing4_iq4_xs_test)

  # Real-GGUF smoke: one full chunk vs the same tokens through the KV cache.  Run by hand; not a ctest entry.
  add_executable(xing4_forward_smoke tests/xing4_gguf/forward_smoke.cu)
  target_include_directories(xing4_forward_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${_strata_gpu_include_directories})
  target_link_libraries(xing4_forward_smoke PRIVATE strata_xing4_gguf strata_kernels
                        strata_warnings ${_strata_gpu_runtime_target})
endif()
