# Fail early, with a readable message, if the toolchain has no std::mdspan.
include(CheckCXXSourceCompiles)

block()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
check_cxx_source_compiles(
  [=[
  #include <mdspan>
  int main() {
    int data[4] = {};
    std::mdspan<int, std::dextents<int, 2>> m(data, 2, 2);
    return m.extent(0) == 2 ? 0 : 1;
  }
  ]=]
  STDLINALG_HAS_STD_MDSPAN)
endblock()

if(NOT STDLINALG_HAS_STD_MDSPAN)
  message(
    FATAL_ERROR
      "stdlinalg needs a C++23 standard library that provides <mdspan>.\n"
      "Supported: GCC 15+, Clang 18+ (with libc++ 18+ or libstdc++ 15+), MSVC 19.39+ (VS 2022 17.9).")
endif()
