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
  std::vector<double> a{2, 99, 1, 4}, bs{2, 9}, xs(2);  // A = [2 0; 1 4]
  std::mdspan A(a.data(), 2, 2);
  std::mdspan b(bs.data(), 2), x(xs.data(), 2);
  triangular_matrix_vector_solve(A, lower_triangle, explicit_diagonal, b, x);  // A x = b
  // the same, overwriting b with x
  triangular_matrix_vector_solve(A, lower_triangle, explicit_diagonal, b);
  std::println("{} {}", xs, bs);
}
