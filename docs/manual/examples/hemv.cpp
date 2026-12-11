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
  using C = std::complex<double>;
  // A = [2 -i; i 3], from its upper triangle; x = (1, i)
  std::vector<C> a{{2, 0}, {0, -1}, {99, 99}, {3, 0}};
  std::vector<C> xs{{1, 0}, {0, 1}}, ys(2);
  hermitian_matrix_vector_product(std::mdspan(a.data(), 2, 2), upper_triangle,
                                  std::mdspan(xs.data(), 2), std::mdspan(ys.data(), 2));
  std::println("{}{:+}i {}{:+}i", ys[0].real(), ys[0].imag(), ys[1].real(), ys[1].imag());
}
