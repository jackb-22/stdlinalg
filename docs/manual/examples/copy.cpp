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
  std::vector<double> a{1, 2, 3, 4, 5, 6}, b(6);
  std::mdspan A(a.data(), 2, 3), B(b.data(), 3, 2);
  copy(transposed(A), B);  // B = A^T
  std::println("{}", b);
}
