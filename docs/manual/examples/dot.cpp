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
  std::vector<double> xs{1, 2, 3}, ys{4, 5, 6};
  std::println("{}", dot(std::mdspan(xs.data(), 3), std::mdspan(ys.data(), 3)));
  std::vector<std::complex<double>> us{{1, 1}, {2, -1}};
  std::mdspan u(us.data(), 2);
  auto d = dot(u, u), dc = dotc(u, u);  // dotc(u, u) is the squared length of u
  std::println("{}{:+}i {}{:+}i", d.real(), d.imag(), dc.real(), dc.imag());
  std::vector<float> fs{1e8f, 1, -1e8f}, ones{1, 1, 1};  // in float, 1e8 + 1 is 1e8
  std::mdspan f(fs.data(), 3), o(ones.data(), 3);
  std::println("{} {}", dot(f, o), dot(f, o, 0.0));     // summed in float, then in double
}
