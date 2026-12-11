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
  std::vector<double> xs{1, 2, 3}, ys{4, 5, 6}, zs(3);
  std::mdspan x(xs.data(), 3), y(ys.data(), 3), z(zs.data(), 3);
  add(x, y, z);                // z = x + y
  add(scaled(-1.0, x), z, z);  // z = z - x; z is also an input
  std::println("{}", zs);
}
