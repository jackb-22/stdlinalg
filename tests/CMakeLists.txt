include(FetchContent)
include(GoogleTest)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
  URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
  DOWNLOAD_EXTRACT_TIMESTAMP ON)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# ---------------------------------------------------------------------------
# Unit tests: every tests/**/test_*.cpp becomes its own executable, so adding a
# test never requires touching this file (and never causes a merge conflict).
# ---------------------------------------------------------------------------
file(GLOB_RECURSE STDLINALG_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")

foreach(source IN LISTS STDLINALG_TEST_SOURCES)
  get_filename_component(name "${source}" NAME_WE)
  add_executable(${name} "${source}")
  target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(${name} PRIVATE stdlinalg::stdlinalg stdlinalg::options GTest::gtest_main)
  gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST)
endforeach()

# ---------------------------------------------------------------------------
# Header self-containment: every public header must compile on its own.
# ---------------------------------------------------------------------------
file(GLOB_RECURSE STDLINALG_HEADERS CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/linalg/*.hpp")

set(header_check_sources "")
foreach(header IN LISTS STDLINALG_HEADERS)
  file(RELATIVE_PATH rel "${PROJECT_SOURCE_DIR}/include" "${header}")
  string(MAKE_C_IDENTIFIER "${rel}" id)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/header_check/${id}.cpp")
  file(CONFIGURE OUTPUT "${out}" CONTENT "#include <${rel}>\n")
  list(APPEND header_check_sources "${out}")
endforeach()

add_library(stdlinalg_header_check OBJECT ${header_check_sources})
target_link_libraries(stdlinalg_header_check PRIVATE stdlinalg::stdlinalg stdlinalg::options)
