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
  std::vector<double> a{1, 2, 3,
                        99, 4, 5,
                        99, 99, 6};  // [1 2 3; 2 4 5; 3 5 6] from its upper triangle
  std::vector<double> xs{1, 1, 1}, ys(3);
  symmetric_matrix_vector_product(std::mdspan(a.data(), 3, 3), upper_triangle,
                                  std::mdspan(xs.data(), 3), std::mdspan(ys.data(), 3));
  std::println("{}", ys);
}
