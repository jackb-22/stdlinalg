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
  auto [c, s, r] = setup_givens_rotation(3.0, 4.0);
  std::vector<double> xs{3, 6}, ys{4, 8};  // rotate the pairs (3, 4) and (6, 8)
  apply_givens_rotation(std::mdspan(xs.data(), 2), std::mdspan(ys.data(), 2), c, s);
  std::println("{} {:.1e}", xs, ys[1]);  // ys[1] is zero up to rounding
}
