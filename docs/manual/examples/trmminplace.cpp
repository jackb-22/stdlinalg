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
  std::vector<double> a{1, 2, 99, 3}, b{1, 1, 1, 1}, c{1, 1, 1, 1};  // A = [1 2; 0 3]
  std::mdspan A(a.data(), 2, 2), B(b.data(), 2, 2), C(c.data(), 2, 2);
  triangular_matrix_left_product(A, upper_triangle, explicit_diagonal, B);   // B = A B
  triangular_matrix_right_product(A, upper_triangle, explicit_diagonal, C);  // C = C A
  std::println("{} {}", b, c);
}
