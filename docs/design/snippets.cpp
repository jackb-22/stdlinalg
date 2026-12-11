// Every code example in the design document, compiled and run. Lines between "// <Sn>" and
// "// </Sn>" are what the document shows; extract.py copies them into code/Sn.cpp.
//
//   g++     -std=c++23 -Wall -Wextra -Wpedantic -Wshadow -Werror -Iinclude docs/design/snippets.cpp
//   clang++ -std=c++23 -Wall -Wextra -Wpedantic -Wshadow -Werror -Iinclude docs/design/snippets.cpp
//
// Expected output is in the comment beside each print.

#include <stdlinalg.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <mdspan>
#include <type_traits>
#include <vector>

void hello() {
  // <S1>
  std::vector<double> xs{1, 2, 3}, ys{4, 5, 6};
  std::mdspan x(xs.data(), 3), y(ys.data(), 3);

  double d = stdlinalg::dot(x, y);                  // 32
  stdlinalg::add(stdlinalg::scaled(2.0, x), y, y);  // y = 2x + y   (axpy)
  // </S1>

  std::cout << "S1 dot = " << d << ", y = " << ys[0] << ' ' << ys[1] << ' ' << ys[2] << '\n';
  // S1 dot = 32, y = 6 9 12
}

void product() {
  // <S2>
  std::array<double, 6> a{1, 2, 3,   // row 0
                          4, 5, 6};  // row 1
  std::array<double, 3> xs{1, 1, 1};
  std::array<double, 2> ys{};
  std::mdspan A(a.data(), 2, 3);
  std::mdspan x(xs.data(), 3), y(ys.data(), 2);

  stdlinalg::matrix_vector_product(A, x, y);  // y = A x = (6, 15)
  // </S2>

  std::cout << "S2 y = " << ys[0] << ' ' << ys[1] << '\n';  // S2 y = 6 15
}

void right_solve() {
  // <S3>
  // A is upper triangular; X_want is the answer the solve must recover.
  std::array<double, 9> a{2, 1, 3,      // row 0
                          0, 4, 5,      // row 1
                          0, 0, 8};     // row 2
  std::array<double, 6> want{1, 2, 3,   // row 0
                             4, 5, 6};  // row 1
  std::array<double, 6> b{}, x{};
  std::mdspan A(a.data(), 3, 3);
  std::mdspan X_want(want.data(), 2, 3), B(b.data(), 2, 3), X(x.data(), 2, 3);

  stdlinalg::matrix_product(X_want, A, B);  // B = X_want A
  stdlinalg::triangular_matrix_matrix_right_solve(A, stdlinalg::upper_triangle,
                                                  stdlinalg::explicit_diagonal, B, X);
  // X == X_want, exactly
  // </S3>

  double err = 0;
  for (std::size_t i = 0; i < X.extent(0); i++) {
    for (std::size_t j = 0; j < X.extent(1); j++) {
      err = std::max(err, std::abs(X[i, j] - X_want[i, j]));
    }
  }
  std::cout << "S3 max |X - X_want| = " << err << '\n';  // S3 max |X - X_want| = 0
}

void views() {
  // <S4>
  std::array<double, 6> a{};
  std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left> A(a.data(), 2, 3);
  auto At = stdlinalg::transposed(A);

  static_assert(std::is_same_v<decltype(At)::layout_type, std::layout_right>);
  static_assert(std::is_same_v<decltype(stdlinalg::transposed(At)), decltype(A)>);
  // </S4>

  std::cout << "S4 At is " << At.extent(0) << 'x' << At.extent(1)
            << ", same data: " << (At.data_handle() == A.data_handle()) << '\n';
  // S4 At is 3x2, same data: 1
}

void combined() {
  // <S7>
  std::array<double, 6> a{1, 2, 3,   // row 0
                          4, 5, 6};  // row 1
  std::array<double, 2> xs{1, 1};
  std::array<double, 3> ys{};
  std::mdspan A(a.data(), 2, 3);
  std::mdspan x(xs.data(), 2), y(ys.data(), 3);

  // y = 2 A^T x: a layout view inside an accessor view; nothing is copied
  stdlinalg::matrix_vector_product(stdlinalg::scaled(2.0, stdlinalg::transposed(A)), x, y);
  // y == (10, 14, 18)
  // </S7>

  std::cout << "S7 y = " << ys[0] << ' ' << ys[1] << ' ' << ys[2] << '\n';  // S7 y = 10 14 18
}

// <S5>
template <class InMat, class InVec, class OutVec>
concept gemv_callable =
    requires(InMat A, InVec x, OutVec y) { stdlinalg::matrix_vector_product(A, x, y); };

using Vector = std::mdspan<double, std::dextents<std::size_t, 1>>;
using Matrix = std::mdspan<double, std::dextents<std::size_t, 2>>;
using ConstVector = std::mdspan<const double, std::dextents<std::size_t, 1>>;

static_assert(gemv_callable<Matrix, Vector, Vector>);
static_assert(!gemv_callable<Vector, Vector, Vector>);       // a vector is not a matrix
static_assert(!gemv_callable<Matrix, Vector, ConstVector>);  // y must be writable
// </S5>

void two_norm() {
  // <S6>
  std::vector<double> vs{1e200, 1e200};
  std::mdspan v(vs.data(), 2);

  double naive = 0;
  for (double e : vs) {
    naive += e * e;  // overflows: sqrt(naive) is inf
  }
  double safe = stdlinalg::vector_two_norm(v);  // 1.41421e+200
  // </S6>

  std::cout << "S6 vector_two_norm = " << safe << ", naive = " << std::sqrt(naive) << '\n';
  // S6 vector_two_norm = 1.41421e+200, naive = inf
}

int main() {
  hello();
  product();
  right_solve();
  views();
  two_norm();
  combined();
}
