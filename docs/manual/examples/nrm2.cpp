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
  std::vector<double> xs{3, 4}, big{1e200, 1e200}, tiny{1e-200, 1e-200};
  std::println("{}", vector_two_norm(std::mdspan(xs.data(), 2)));
  std::println("{:.6} {:.6}", vector_two_norm(std::mdspan(big.data(), 2)),
               vector_two_norm(std::mdspan(tiny.data(), 2)));
}
