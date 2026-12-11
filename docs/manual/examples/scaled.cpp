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
  std::vector<double> xs{1, 2, 3}, ys{10, 20, 30};
  std::mdspan x(xs.data(), 3), y(ys.data(), 3);
  add(scaled(2.0, x), y, y);   // y = 2x + y, the BLAS operation axpy
  auto half = scaled(0.5, x);  // a read-only view; xs is unchanged
  std::println("{} {} {} {}", ys, half[2], half.accessor().scaling_factor(), xs);
}
