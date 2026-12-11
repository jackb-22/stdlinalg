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
  std::vector<double> xs{1, 2}, ys{3, 4}, a(4);
  std::mdspan x(xs.data(), 2), y(ys.data(), 2);
  std::mdspan A(a.data(), 2, 2);
  matrix_rank_1_update(x, y, A);     // A = x y^T
  matrix_rank_1_update(x, y, A, A);  // A = A + x y^T
  std::println("{}", a);
}
