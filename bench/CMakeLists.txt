include(FetchContent)

FetchContent_Declare(
  benchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
  URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
  DOWNLOAD_EXTRACT_TIMESTAMP ON)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

find_package(BLAS)
if(BLA_VENDOR STREQUAL "OpenBLAS")
  find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
  set(CBLAS_LIBRARIES ${BLAS_LIBRARIES})
else()
  find_path(CBLAS_INCLUDE_DIR cblas.h)
  find_library(CBLAS_LIBRARY cblas)
  if(CBLAS_LIBRARY)
    set(CBLAS_LIBRARIES ${CBLAS_LIBRARY} ${BLAS_LIBRARIES})
  endif()
endif()
if(BLAS_FOUND AND CBLAS_INCLUDE_DIR AND CBLAS_LIBRARIES)
  message(STATUS "stdlinalg benchmarks: cblas baselines from ${CBLAS_LIBRARIES}")
else()
  message(STATUS "stdlinalg benchmarks: no cblas baselines")
endif()

file(GLOB STDLINALG_BENCH_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/bench_*.cpp")

foreach(source IN LISTS STDLINALG_BENCH_SOURCES)
  get_filename_component(name "${source}" NAME_WE)
  add_executable(${name} "${source}")
  target_link_libraries(${name} PRIVATE stdlinalg::stdlinalg stdlinalg::options benchmark::benchmark_main)
  target_compile_definitions(${name} PRIVATE STDLINALG_FORCE_BUNDLED)
  if(BLAS_FOUND AND CBLAS_INCLUDE_DIR AND CBLAS_LIBRARIES)
    target_include_directories(${name} PRIVATE "${CBLAS_INCLUDE_DIR}")
    target_link_libraries(${name} PRIVATE ${CBLAS_LIBRARIES})
    target_compile_definitions(${name} PRIVATE STDLINALG_BENCH_CBLAS
                                               $<$<STREQUAL:${BLA_VENDOR},OpenBLAS>:STDLINALG_BENCH_OPENBLAS>)
  endif()
endforeach()
