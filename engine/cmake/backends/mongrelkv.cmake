# cmake/backends/mongrelkv.cmake - strata_mongrelkv: Mindfall MongrelKV (MKKV v1/v2 sparse global-only KV,
# MHSP v1/v2 Qwen4 hybrid recurrent/QSA/PLE state, and CHSP v1/v2 validated fail-closed) adapter library.
#
# Consumes the canonical single-header `<mongrelkv.h>` library directly (zero duplicated wire codec code).
# Portable C++20, zero GPU and zero ggml dependency; registered in `cpu-check` when `mongrelkv.h` is found.
#
#   STRATA_BUILD_MONGRELKV   opt-in build switch (OFF by default unless STRATA_BUILD_TESTS is ON and header found)
#   MONGRELKV_INCLUDE_DIR    optional CMake/environment hint pointing to the directory containing `mongrelkv.h`
set(_strata_mongrelkv_root "${CMAKE_CURRENT_LIST_DIR}/../..")
option(STRATA_BUILD_MONGRELKV "Build strata_mongrelkv (Mindfall MongrelKV v1/v2 adapter) without the tests" OFF)

macro(strata_mongrelkv)
  find_path(STRATA_MONGRELKV_INCLUDE_DIR
    NAMES mongrelkv.h
    HINTS "${MONGRELKV_INCLUDE_DIR}" "$ENV{MONGRELKV_INCLUDE_DIR}"
    PATHS "${_strata_mongrelkv_root}/../../mongrelkv/c"
    NO_CMAKE_FIND_ROOT_PATH)

  if(STRATA_MONGRELKV_INCLUDE_DIR AND (STRATA_BUILD_TESTS OR STRATA_BUILD_MONGRELKV))
    find_package(Threads REQUIRED)
    add_library(strata_mongrelkv STATIC ${_strata_mongrelkv_root}/src/core/mongrelkv.cpp)
    target_include_directories(strata_mongrelkv
      PUBLIC  ${_strata_mongrelkv_root}/include
      PRIVATE "${STRATA_MONGRELKV_INCLUDE_DIR}" ${_strata_mongrelkv_root}/src/glimmer)
    target_compile_features(strata_mongrelkv PUBLIC cxx_std_20)
    target_link_libraries(strata_mongrelkv PRIVATE Threads::Threads)
    if(TARGET strata_warnings)
      target_link_libraries(strata_mongrelkv PRIVATE strata_warnings)
    endif()
    if(NOT MSVC)
      target_compile_options(strata_mongrelkv PRIVATE -Wall -Wextra -Werror)
    endif()
    if(UNIX)
      target_link_libraries(strata_mongrelkv PRIVATE m)
    endif()
    if(TARGET strata)
      target_link_libraries(strata PRIVATE strata_mongrelkv)
      target_compile_definitions(strata PRIVATE STRATA_HAVE_MONGRELKV=1)
    endif()

    if(STRATA_BUILD_TESTS)
      add_executable(mongrelkv_test
        ${_strata_mongrelkv_root}/tests/core/mongrelkv_test.cpp
        ${_strata_mongrelkv_root}/src/core/conversation_file.cpp)
      target_include_directories(mongrelkv_test
        PRIVATE ${_strata_mongrelkv_root}/include
                "${STRATA_MONGRELKV_INCLUDE_DIR}"
                ${_strata_mongrelkv_root}/src/glimmer)
      target_link_libraries(mongrelkv_test PRIVATE strata_mongrelkv Threads::Threads)
      if(NOT MSVC)
        target_compile_options(mongrelkv_test PRIVATE -Wall -Wextra -Werror)
      endif()
      if(UNIX)
        target_link_libraries(mongrelkv_test PRIVATE m)
      endif()
      add_test(NAME mongrelkv_test COMMAND mongrelkv_test)
      set_tests_properties(mongrelkv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endif()
  elseif(STRATA_BUILD_MONGRELKV)
    message(FATAL_ERROR "STRATA_BUILD_MONGRELKV=ON but mongrelkv.h was not found (set -DMONGRELKV_INCLUDE_DIR=<path>)")
  endif()
endmacro()
