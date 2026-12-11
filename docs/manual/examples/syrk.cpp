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
  std::vector<double> a{1, 2, 3, 4, 5, 6}, c(4);  // A is 2 x 3
  std::mdspan A(a.data(), 2, 3), C(c.data(), 2, 2);
  // C = A A^T, upper triangle only
  symmetric_matrix_rank_k_update(1.0, A, C, upper_triangle);
  std::println("{}", c);
}
