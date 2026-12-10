include(CheckCXXSourceCompiles)

option(STDLINALG_USE_KOKKOS_MDSPAN "Use Kokkos mdspan even when std::mdspan is available" OFF)

if(STDLINALG_USE_KOKKOS_MDSPAN)
  set(STDLINALG_HAS_STD_MDSPAN FALSE)
else()
  block()
  if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 23)
  endif()
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  check_cxx_source_compiles(
    [=[
    #include <version>
    #if !defined(__cpp_lib_mdspan) || __cpp_lib_mdspan < 202207L
    #error "no std::mdspan"
    #endif
    #include <mdspan>
    int main() {
      int data[4] = {};
      std::mdspan<int, std::dextents<int, 2>> m(data, 2, 2);
      return m.extent(0) == 2 ? 0 : 1;
    }
    ]=]
    STDLINALG_HAS_STD_MDSPAN)
  endblock()
endif()

if(NOT STDLINALG_HAS_STD_MDSPAN)
  find_package(mdspan QUIET CONFIG)
  if(NOT TARGET std::mdspan)
    include(FetchContent)
    set(MDSPAN_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(MDSPAN_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(MDSPAN_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(MDSPAN_ENABLE_COMP_BENCH OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
      mdspan
      URL https://github.com/kokkos/mdspan/archive/refs/tags/mdspan-0.6.0.tar.gz
      URL_HASH SHA256=79f94d7f692cbabfbaff6cd0d3434704435c853ee5087b182965fa929a48a592
      SYSTEM
      DOWNLOAD_EXTRACT_TIMESTAMP ON)
    FetchContent_MakeAvailable(mdspan)
  endif()
endif()
