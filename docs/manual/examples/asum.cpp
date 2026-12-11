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
  std::vector<double> xs{1, -2, 3};
  std::vector<std::complex<double>> zs{{3, -4}};
  std::println("{}", vector_abs_sum(std::mdspan(xs.data(), 3)));
  std::println("{}", vector_abs_sum(std::mdspan(zs.data(), 1), 0.0));  // |3| + |-4|
}
