# strata-nemotron: NVIDIA Nemotron 3.5 Lightning (nemotron_h_moe) GGUF engine.  SPR: all of it lives in src/nemotron;
# the engine core (generate.cpp) only includes the entry and dispatches: strata::nemotron::run(argc, argv).
# Opt-in: STRATA_BUILD_NEMOTRON=ON (the default build has no Nemotron; `strata --families` lists it only in this build).
add_library(strata_nemotron STATIC
    src/nemotron/geometry/geometry.cpp
    src/nemotron/tensor/tensor.cpp
    src/nemotron/weights/weights.cpp
    src/nemotron/forward/forward.cpp
    src/nemotron/tokenizer/tokenizer.cpp
    src/nemotron/http/server.cpp
    src/nemotron/http/json.cpp
    src/nemotron/http/chat.cpp
    src/nemotron/http/seq_batch.cpp
    src/nemotron/serve/serve.cpp
    src/core/block_stats_log.cpp
    src/core/feature_ledger.cpp
    src/nemotron/gpu/init.cu
    src/nemotron/gpu/state.cu
    src/nemotron/gpu/stage.cu
    src/nemotron/gpu/decode.cu
    src/nemotron/gpu/moe_decode.cu
    src/nemotron/gpu/batch_decode.cu
    src/nemotron/gpu/verify_rows.cu
    src/nemotron/gpu/cpu_lane.cu
    src/nemotron/gpu/prefill_layers.cu
    src/nemotron/gpu/prefill_moe.cu
    src/nemotron/gpu/prefill.cu
    src/nemotron/gpu/bench.cu
    src/nemotron/cli/main.cpp)
target_include_directories(strata_nemotron PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nemotron)
target_include_directories(strata_nemotron PRIVATE ${_strata_gpu_include_directories})
target_link_libraries(strata_nemotron PUBLIC strata_engine PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
if(WIN32)
  target_link_libraries(strata_nemotron PRIVATE ws2_32)
endif()
target_link_libraries(strata PRIVATE strata_nemotron)
target_include_directories(strata PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/nemotron)
target_compile_definitions(strata PRIVATE STRATA_HAVE_NEMOTRON=1)

# strata-nemotron.exe: the same family code as a standalone stand (banner snapshots, porting A/B), so a
# nemotron-only change links on its own instead of rebuilding the unified engine.  Only exists with
# STRATA_BUILD_NEMOTRON=ON, so the default presets never see the extra target.
add_executable(strata-nemotron src/nemotron/cli/exe_main.cpp)
target_include_directories(strata-nemotron PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nemotron)
target_link_libraries(strata-nemotron PRIVATE strata_nemotron ${_strata_gpu_runtime_target})
if(WIN32)
  target_link_libraries(strata-nemotron PRIVATE ws2_32)
endif()
