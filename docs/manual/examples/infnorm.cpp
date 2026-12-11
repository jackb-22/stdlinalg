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
  std::vector<double> a{1, -2, 3, 4};  // A = [1 -2; 3 4]
  std::println("{}", matrix_inf_norm(std::mdspan(a.data(), 2, 2)));
}
