// An example from the stdlinalg Reference Manual (docs/manual). check.sh builds and runs it.
#include <stdlinalg.hpp>
#include <complex>
#include <cstdint>
#include <mdspan>
#include <print>
#include <type_traits>
#include <vector>
using namespace stdlinalg;

int main() {
  using C = std::complex<double>;
  std::vector<C> a{{1, 1}, {2, 0}, {3, 0}, {4, -1}};  // A = [1+i 2; 3 4-i]
  auto Ah = conjugate_transposed(std::mdspan(a.data(), 2, 2));
  std::println("{} {}", Ah[0, 1].real(), Ah[1, 1].imag());
}
