# engine/src/glm54/CMakeLists.txt
# The dedicated GLM-5.4 (glm-loop) family launcher. The engine math lives in the universal
# runner (the oracle). This executable supplies launch defaults and delegates to that library.
add_library(strata_glm54 STATIC glm54_main.cpp)
add_executable(strata-glm54 glm54_cli.cpp)
set_target_properties(strata_glm54 strata-glm54 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
target_include_directories(strata_glm54 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/universal_gguf
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(strata_glm54 PRIVATE strata_universal)
target_link_libraries(strata-glm54 PRIVATE strata_glm54)
if(MSVC)
    target_compile_options(strata_glm54 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2;/utf-8>)
    strata_utf8_manifest(strata-glm54)
endif()
