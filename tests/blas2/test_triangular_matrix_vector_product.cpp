#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <algorithm>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::triangular_matrix_vector_product;

template <class T>
class Trmv : public ::testing::Test {};
TYPED_TEST_SUITE(Trmv, test::ValueTypes);

template <class A, class X>
auto reference(A a, auto t, auto d, X x) {
  constexpr bool lower = std::is_same_v<decltype(t), stdlinalg::lower_triangle_t>;
  constexpr bool unit = std::is_same_v<decltype(d), stdlinalg::implicit_unit_diagonal_t>;
  std::vector<typename X::value_type> y(std::size_t(x.extent(0)));
  for (int i = 0; i < a.extent(0); i++) {
    for (int j = 0; j < a.extent(1); j++) {
      if (i == j) {
        y[std::size_t(i)] += unit ? x[j] : stdlinalg::detail::at(a, i, j) * x[j];
      } else if (lower ? j < i : j > i) {
        y[std::size_t(i)] += stdlinalg::detail::at(a, i, j) * x[j];
      }
    }
  }
  return y;
}

template <class T, class Layout, class Extents>
void check(Extents e, auto t, auto d) {
  int n = int(e.extent(0));
  auto [a, A] = test::make<T, Layout>(e, 1);
  auto [x, X] = test::make<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 1>(n), 2);
  auto [y, Y] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 3);
  auto [z, Z] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 4);
  test::poison_unused(A, t, d);
  auto r = reference(A, t, d, X);
  auto R = stdlinalg::detail::mds::mdspan(r.data(), n);

  triangular_matrix_vector_product(A, t, d, X, Z);
  EXPECT_LINALG_NEAR(Z, R);

  for (int i = 0; i < n; i++) {
    r[std::size_t(i)] += Y[i];
  }
  triangular_matrix_vector_product(A, t, d, X, Y, Z);
  EXPECT_LINALG_NEAR(Z, R);
  triangular_matrix_vector_product(A, t, d, X, Y, Y);
  EXPECT_LINALG_NEAR(Y, R);

  std::ranges::copy(reference(A, t, d, X), r.begin());
  triangular_matrix_vector_product(A, t, d, X);
  EXPECT_LINALG_NEAR(X, R);
}

template <class T, class Extents>
void check_all(Extents e) {
  using stdlinalg::explicit_diagonal, stdlinalg::implicit_unit_diagonal;
  using stdlinalg::lower_triangle, stdlinalg::upper_triangle;
  auto layouts = [&](auto t, auto d) {
    check<T, stdlinalg::detail::mds::layout_left>(e, t, d);
    check<T, stdlinalg::detail::mds::layout_right>(e, t, d);
    check<T, stdlinalg::detail::mds::layout_stride>(e, t, d);
  };
  layouts(lower_triangle, explicit_diagonal);
  layouts(lower_triangle, implicit_unit_diagonal);
  layouts(upper_triangle, explicit_diagonal);
  layouts(upper_triangle, implicit_unit_diagonal);
}

TYPED_TEST(Trmv, MatchesReference) {
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(9, 9));
  check_all<TypeParam>(stdlinalg::detail::mds::extents<int, 4, 4>{});
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(1, 1));
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 0));
}

TYPED_TEST(Trmv, PackedLayouts) {
  using stdlinalg::column_major_t, stdlinalg::row_major_t;
  using stdlinalg::explicit_diagonal, stdlinalg::implicit_unit_diagonal;
  using stdlinalg::layout_blas_packed, stdlinalg::lower_triangle, stdlinalg::lower_triangle_t;
  using stdlinalg::upper_triangle, stdlinalg::upper_triangle_t;
  for (int n : {0, 1, 5}) {
    auto e = stdlinalg::detail::mds::dextents<int, 2>(n, n);
    check<TypeParam, layout_blas_packed<upper_triangle_t, column_major_t>>(e, upper_triangle,
                                                                           explicit_diagonal);
    check<TypeParam, layout_blas_packed<upper_triangle_t, row_major_t>>(e, upper_triangle,
                                                                        implicit_unit_diagonal);
    check<TypeParam, layout_blas_packed<lower_triangle_t, column_major_t>>(e, lower_triangle,
                                                                           implicit_unit_diagonal);
    check<TypeParam, layout_blas_packed<lower_triangle_t, row_major_t>>(e, lower_triangle,
                                                                        explicit_diagonal);
  }
}

template <class Layout>
void check_order(auto t, auto d) {
  using test::mat2;
  std::vector<mat2> a(25), x(5), y(5), z(5), r(5);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<short, 2>, Layout> A(
      a.data(), short(5), short(5));
  auto X = stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<short, 1>>(
      x.data(), short(5));
  test::fill_mat2(A, 1);
  test::fill_mat2(X, 2);
  test::fill_mat2(stdlinalg::detail::mds::mdspan(y.data(), 5), 3);
  auto ref = reference(A, t, d, X);
  for (std::size_t i = 0; i < 5; i++) {
    r[i] = y[i] + ref[i];
  }
  triangular_matrix_vector_product(A, t, d, X, stdlinalg::detail::mds::mdspan(y.data(), 5),
                                   stdlinalg::detail::mds::mdspan(z.data(), 5));
  EXPECT_EQ(z, r);
  triangular_matrix_vector_product(A, t, d, X);
  EXPECT_EQ(x, ref);
}

TEST(Trmv, KeepsProductOrder) {
  using stdlinalg::explicit_diagonal, stdlinalg::implicit_unit_diagonal;
  using stdlinalg::lower_triangle, stdlinalg::upper_triangle;
  auto all = [](auto t, auto d) {
    check_order<stdlinalg::detail::mds::layout_left>(t, d);
    check_order<stdlinalg::detail::mds::layout_right>(t, d);
  };
  all(lower_triangle, explicit_diagonal);
  all(lower_triangle, implicit_unit_diagonal);
  all(upper_triangle, explicit_diagonal);
  all(upper_triangle, implicit_unit_diagonal);
}
