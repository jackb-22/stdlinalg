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
  std::vector<double> xs{1, 2}, ys{3, 4};
  swap_elements(std::mdspan(xs.data(), 2), std::mdspan(ys.data(), 2));
  std::println("{} {}", xs, ys);
}
