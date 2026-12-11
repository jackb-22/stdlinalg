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
  std::vector<double> a{1, 0, 0, 1}, b{1, 2, 3, 4}, c(4);  // A = I
  std::mdspan A(a.data(), 2, 2), B(b.data(), 2, 2), C(c.data(), 2, 2);
  // C = A B^T + B A^T, lower triangle only
  symmetric_matrix_rank_2k_update(A, B, C, lower_triangle);
  std::println("{}", c);
}
