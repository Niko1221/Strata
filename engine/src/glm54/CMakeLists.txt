# engine/src/glm54/CMakeLists.txt
# The dedicated GLM-5.4 (glm-loop) family launcher. The engine math lives in the universal
# runner (the oracle); this target is the family-facing program: glm54-specific defaults
# (loop gates, DFlash2 taps, the n-gram sidecar, GSQ-RCO quants) are pre-set here and the
# run is delegated to the universal core.
add_executable(strata-glm54 glm54_main.cpp)
set_target_properties(strata-glm54 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
target_include_directories(strata-glm54 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/universal_gguf
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(strata-glm54 PRIVATE strata_universal)
if(MSVC)
    target_compile_options(strata-glm54 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2;/utf-8>)
    strata_utf8_manifest(strata-glm54)
endif()
