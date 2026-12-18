# engine/src/custom_moe/CMakeLists.txt - Opt-in 3-tier VRAM/RAM/SSD custom MoE + LoRA engine (`strata-custom-moe`)

find_package(Threads REQUIRED)

add_library(strata_custom_moe_lib STATIC
  lora_adapter.cpp
  custom_moe_model.cpp
  ${CMAKE_SOURCE_DIR}/src/platform/direct_file.cpp
)
target_include_directories(strata_custom_moe_lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(strata_custom_moe_lib PUBLIC Threads::Threads)

add_executable(strata-custom-moe custom_moe_main.cpp)
strata_utf8_manifest(strata-custom-moe)
target_link_libraries(strata-custom-moe PRIVATE strata_custom_moe_lib)

if(STRATA_BUILD_TESTS)
  add_executable(lora_adapter_test lora_adapter_test.cpp)
  target_link_libraries(lora_adapter_test PRIVATE strata_custom_moe_lib)
  add_test(NAME lora_adapter_test COMMAND lora_adapter_test)

  add_executable(custom_moe_test custom_moe_test.cpp)
  target_link_libraries(custom_moe_test PRIVATE strata_custom_moe_lib)
  add_test(NAME custom_moe_test COMMAND custom_moe_test)

  add_executable(npu_delegate_test npu_delegate_test.cpp)
  target_link_libraries(npu_delegate_test PRIVATE strata_custom_moe_lib)
  add_test(NAME npu_delegate_test COMMAND npu_delegate_test)
endif()
