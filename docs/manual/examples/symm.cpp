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
  // A = [2 1; 1 3], from its upper triangle
  std::vector<double> a{2, 1, 99, 3}, b{1, 2, 3, 4}, c(4);
  std::mdspan A(a.data(), 2, 2), B(b.data(), 2, 2), C(c.data(), 2, 2);
  symmetric_matrix_product(A, upper_triangle, B, C);  // C = A B, A symmetric
  std::println("{}", c);
  symmetric_matrix_product(B, A, upper_triangle, C);  // C = B A, A symmetric
  std::println("{}", c);
}
