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
  std::vector<double> a{1, 2, 3, 4}, b{5, 6, 7, 8}, c(4);
  std::mdspan A(a.data(), 2, 2), B(b.data(), 2, 2), C(c.data(), 2, 2);
  matrix_product(A, B, C);                 // C = A B
  matrix_product(transposed(A), B, C, C);  // C = C + A^T B
  std::println("{}", c);
}
