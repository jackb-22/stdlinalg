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
  std::println("{} {} {}", c, s, r);
  auto g = setup_givens_rotation(-3.0, 4.0);  // r takes the sign of a
  std::println("{} {} {}", g.c, g.s, g.r);
}
