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
  std::vector<double> a{1, 2, 99, 3}, xs{1, 1}, ys(2);  // A = [1 2; 0 3]
  std::mdspan A(a.data(), 2, 2);
  std::mdspan x(xs.data(), 2), y(ys.data(), 2);
  triangular_matrix_vector_product(A, upper_triangle, explicit_diagonal, x, y);  // y = A x
  // x = A x, taking the diagonal as ones
  triangular_matrix_vector_product(A, upper_triangle, implicit_unit_diagonal, x);
  std::println("{} {}", ys, xs);
}
