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
  std::vector<double> a{1, 2, 3, 4, 5, 6}, xs{1, 1, 1}, ys(2), zs{1, 1};
  std::mdspan A(a.data(), 2, 3);
  std::mdspan x(xs.data(), 3), y(ys.data(), 2), z(zs.data(), 2);
  matrix_vector_product(A, x, y);                               // y = A x
  matrix_vector_product(scaled(2.0, A), x, scaled(3.0, z), z);  // z = 2 A x + 3 z
  matrix_vector_product(transposed(A), y, x);                   // x = A^T y
  std::println("{} {} {}", ys, zs, xs);
}
