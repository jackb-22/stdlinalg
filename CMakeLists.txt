cmake_minimum_required(VERSION 3.25)

project(
  stdlinalg
  VERSION 0.1.0
  DESCRIPTION "An implementation of C++26 std::linalg on top of std::mdspan"
  LANGUAGES CXX)

option(STDLINALG_BUILD_TESTS "Build the stdlinalg test suite" ${PROJECT_IS_TOP_LEVEL})
option(STDLINALG_BUILD_BENCHMARKS "Build the stdlinalg benchmarks" OFF)
option(STDLINALG_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(STDLINALG_SANITIZE "Build tests with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(STDLINALG_FORCE_BUNDLED "Use this implementation even if the standard library has <linalg>" OFF)
option(STDLINALG_TEST_STD "Run the tests against the standard library's <linalg> instead" OFF)

if(PROJECT_IS_TOP_LEVEL)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(CheckMdspan)
include(ProjectOptions)

add_library(stdlinalg INTERFACE)
add_library(stdlinalg::stdlinalg ALIAS stdlinalg)

target_include_directories(
  stdlinalg INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
                      $<INSTALL_INTERFACE:include>)
if(STDLINALG_HAS_STD_MDSPAN)
  target_compile_features(stdlinalg INTERFACE cxx_std_23)
else()
  target_compile_features(stdlinalg INTERFACE cxx_std_20)
  target_link_libraries(stdlinalg INTERFACE std::mdspan)
  target_compile_definitions(stdlinalg INTERFACE STDLINALG_USE_EXPERIMENTAL_MDSPAN)
endif()
if(STDLINALG_FORCE_BUNDLED)
  target_compile_definitions(stdlinalg INTERFACE STDLINALG_FORCE_BUNDLED)
endif()

if(STDLINALG_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(STDLINALG_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
