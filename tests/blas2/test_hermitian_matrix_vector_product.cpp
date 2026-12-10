#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::hermitian_matrix_vector_product;
using stdlinalg::lower_triangle;
using stdlinalg::upper_triangle;

template <class T>
class Hemv : public ::testing::Test {};
TYPED_TEST_SUITE(Hemv, test::ValueTypes);

// std::complex gets conjugated / its real part; real numbers and test::mat2 are used as they are
template <class T>
T conj_if_complex(T x) {
  if constexpr (requires { x.imag(); }) {
    return std::conj(x);
  } else {
    return x;
  }
}

template <class T>
T real_if_complex(T x) {
  if constexpr (requires { x.imag(); }) {
    return T(x.real());
  } else {
    return x;
  }
}

// y = H x, where H is the Hermitian matrix that triangle t of a describes
template <class A, class X>
auto reference(A a, auto t, X x) {
  using T = typename X::value_type;
  constexpr bool lower = std::is_same_v<decltype(t), stdlinalg::lower_triangle_t>;
  std::vector<T> y(std::size_t(x.extent(0)));
  for (int i = 0; i < int(a.extent(0)); i++) {
    for (int j = 0; j < int(a.extent(1)); j++) {
      T h = i == j             ? real_if_complex(T(stdlinalg::detail::at(a, i, i)))
            : lower == (j < i) ? T(stdlinalg::detail::at(a, i, j))
                               : conj_if_complex(T(stdlinalg::detail::at(a, j, i)));
      y[std::size_t(i)] += h * x[j];
    }
  }
  return y;
}

template <class T, class Layout, class Extents>
void check(Extents e, auto t) {
  int n = int(e.extent(0));
  auto [a, A] = test::make<T, Layout>(e, 1);  // complex diagonals have nonzero imaginary parts
  test::poison_unused(A, t, stdlinalg::explicit_diagonal);  // NaN outside t
  auto [x, X] = test::make<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 1>(n), 2);
  auto [y, Y] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 3);
  auto [z, Z] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 4);
  auto r = reference(A, t, X);
  auto R = stdlinalg::detail::mds::mdspan(r.data(), n);

  hermitian_matrix_vector_product(A, t, X, Z);
  EXPECT_LINALG_NEAR(Z, R, n);

  for (int i = 0; i < n; i++) {
    r[std::size_t(i)] += Y[i];
  }
  hermitian_matrix_vector_product(A, t, X, Y, Z);
  EXPECT_LINALG_NEAR(Z, R, n);
  hermitian_matrix_vector_product(A, t, X, Y, Y);  // z aliases y
  EXPECT_LINALG_NEAR(Y, R, n);
}

template <class T, class Extents>
void check_all(Extents e) {
  auto layouts = [&](auto t) {
    check<T, stdlinalg::detail::mds::layout_left>(e, t);
    check<T, stdlinalg::detail::mds::layout_right>(e, t);
    check<T, stdlinalg::detail::mds::layout_stride>(e, t);
  };
  layouts(lower_triangle);
  layouts(upper_triangle);
}

TYPED_TEST(Hemv, MatchesReference) {
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(9, 9));
  check_all<TypeParam>(stdlinalg::detail::mds::extents<int, 4, 4>{});
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(1, 1));
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 0));
}

// The two triangles of a Hermitian matrix give the same product, and the imaginary part of the
// diagonal is ignored
TEST(Hemv, BothTrianglesAgree) {
  using cd = std::complex<double>;
  // H = [[2, 1-i], [1+i, 3]]; the diagonal's imaginary parts must be ignored
  std::vector<cd> h{{2, 5}, {1, -1}, {1, 1}, {3, -7}}, x{{1, 0}, {0, 1}}, y(2), z(2);
  auto H = stdlinalg::detail::mds::mdspan(h.data(), 2, 2);
  auto X = stdlinalg::detail::mds::mdspan(x.data(), 2);
  hermitian_matrix_vector_product(H, upper_triangle, X,
                                  stdlinalg::detail::mds::mdspan(y.data(), 2));
  hermitian_matrix_vector_product(H, lower_triangle, X,
                                  stdlinalg::detail::mds::mdspan(z.data(), 2));
  std::vector<cd> expect{cd(2, 0) + cd(1, -1) * cd(0, 1), cd(1, 1) + cd(3, 0) * cd(0, 1)};
  EXPECT_EQ(y, expect);
  EXPECT_EQ(z, expect);
}

TEST(Hemv, StaticExtentsAndConstInputs) {
  std::vector<double> a{1, 2, 0, 3}, x{1, 1}, y{10, 20}, z(2);
  stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::extents<int, 2, 2>> A(
      a.data());
  stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::extents<int, 2>> X(x.data());
  stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<std::size_t, 1>> Y(
      y.data(), 2);
  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::extents<int, 2>> Z(z.data());
  hermitian_matrix_vector_product(A, upper_triangle, X, Z);  // [[1, 2], [2, 3]]
  EXPECT_EQ(z, (std::vector<double>{3, 5}));
  hermitian_matrix_vector_product(A, upper_triangle, X, Y, Z);
  EXPECT_EQ(z, (std::vector<double>{13, 25}));
}

// Noncommutative elements: each term is A[i, j] * x[j], in that order
template <class Layout>
void check_order(auto t) {
  using test::mat2;
  std::vector<mat2> a(16), x(4), y(4);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>, Layout> A(a.data(),
                                                                                           4, 4);
  auto X = stdlinalg::detail::mds::mdspan(x.data(), 4);
  test::fill_mat2(A, 1);
  test::fill_mat2(X, 2);
  hermitian_matrix_vector_product(A, t, X, stdlinalg::detail::mds::mdspan(y.data(), 4));
  EXPECT_EQ(y, reference(A, t, X));
}

TEST(Hemv, KeepsProductOrder) {
  check_order<stdlinalg::detail::mds::layout_left>(lower_triangle);
  check_order<stdlinalg::detail::mds::layout_right>(upper_triangle);
}
