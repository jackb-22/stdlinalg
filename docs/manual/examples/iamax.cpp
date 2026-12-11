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
  std::vector<double> xs{1, -7, 7, 2}, none;
  std::println("{}", vector_idx_abs_max(std::mdspan(xs.data(), 4)));
  std::println("{}", vector_idx_abs_max(std::mdspan(none.data(), 0)) == SIZE_MAX);
}
