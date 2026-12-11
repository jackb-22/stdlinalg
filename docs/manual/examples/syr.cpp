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
  std::vector<double> xs{1, 2}, a(4);
  // A = 2 x x^T, upper triangle only
  symmetric_matrix_rank_1_update(2.0, std::mdspan(xs.data(), 2),
                                 std::mdspan(a.data(), 2, 2), upper_triangle);
  std::println("{}", a);
}
