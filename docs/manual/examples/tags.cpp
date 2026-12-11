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
  std::vector<double> a{2, 1, 99, 4};  // A = [2 1; 0 4]; the 99 is never read
  std::mdspan A(a.data(), 2, 2);
  std::vector<double> xs{4, 8}, ys{4, 8};
  std::mdspan x(xs.data(), 2), y(ys.data(), 2);
  triangular_matrix_vector_solve(A, upper_triangle, explicit_diagonal, x);
  triangular_matrix_vector_solve(A, upper_triangle, implicit_unit_diagonal, y);
  std::println("{} {}", xs, ys);
}
