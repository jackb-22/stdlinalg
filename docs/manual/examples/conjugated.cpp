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
  std::vector<std::complex<double>> zs{{1, 2}, {3, -4}};
  std::mdspan z(zs.data(), 2);
  auto zc = conjugated(z);
  std::println("{} {}", zc[0].imag(), zc[1].imag());
  std::println("{}", std::is_same_v<decltype(conjugated(zc)), decltype(z)>);
}
