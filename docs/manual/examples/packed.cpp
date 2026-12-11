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
  // The symmetric matrix [1 2 3; 2 4 5; 3 5 6], its upper triangle stored by columns
  std::vector<double> p{1, 2, 4, 3, 5, 6}, xs{1, 1, 1}, ys(3);
  using Packed = layout_blas_packed<upper_triangle_t, column_major_t>;
  std::mdspan<double, std::dextents<int, 2>, Packed> A(p.data(), 3, 3);
  std::println("{} {} {}", A.mapping().required_span_size(), A[2, 0], A[0, 2]);
  symmetric_matrix_vector_product(A, upper_triangle, std::mdspan(xs.data(), 3),
                                  std::mdspan(ys.data(), 3));
  std::println("{}", ys);
}
