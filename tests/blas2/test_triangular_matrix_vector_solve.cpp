#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <algorithm>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::triangular_matrix_vector_product;
using stdlinalg::triangular_matrix_vector_solve;

template <class T>
class Trsv : public ::testing::Test {};
TYPED_TEST_SUITE(Trsv, test::ValueTypes);

template <class A>
void condition(A a) {
  using T = typename A::value_type;
  for (int i = 0; i < a.extent(0); i++) {
    for (int j = 0; j < a.extent(1); j++) {
      if (i != j && stdlinalg::detail::is_layout_blas_packed<typename A::layout_type> && i > j) {
        continue;
      }
      stdlinalg::detail::at(a, i, j) =
          i == j ? stdlinalg::detail::at(a, i, j) + T(2)
                 : stdlinalg::detail::at(a, i, j) / test::real_t<T>(a.extent(0));
    }
  }
}

template <class T, class Layout, class Extents>
void check(Extents e, auto t, auto d) {
  int n = int(e.extent(0));
  auto [a, A] = test::make<T, Layout>(e, 1);
  auto [b, B] = test::make<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 1>(n), 2);
  auto [x, X] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 3);
  condition(A);
  test::poison_unused(A, t, d);

  triangular_matrix_vector_solve(A, t, d, B, X);
  triangular_matrix_vector_product(A, t, d, X);
  EXPECT_LINALG_NEAR(X, B);

  std::vector<T> c(b);
  auto C = stdlinalg::detail::mds::mdspan(c.data(), B.mapping());
  triangular_matrix_vector_solve(A, t, d, C);
  triangular_matrix_vector_product(A, t, d, C);
  EXPECT_LINALG_NEAR(C, B);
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

TYPED_TEST(Trsv, MultipliesBack) {
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(12, 12));
  check_all<TypeParam>(stdlinalg::detail::mds::extents<int, 4, 4>{});
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(1, 1));
  check_all<TypeParam>(stdlinalg::detail::mds::dextents<int, 2>(0, 0));
}

TYPED_TEST(Trsv, PackedLayouts) {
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

TEST(Trsv, UsesTheGivenDivide) {
  std::vector<double> a{2, 0, 1, 4}, b{2, 9}, x(2);
  auto A = stdlinalg::detail::mds::mdspan(a.data(), 2, 2);
  int calls = 0;
  auto divide = [&](double p, double q) {
    calls++;
    return p * (1 / q);
  };
  triangular_matrix_vector_solve(A, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal,
                                 stdlinalg::detail::mds::mdspan(b.data(), 2),
                                 stdlinalg::detail::mds::mdspan(x.data(), 2), divide);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(x, (std::vector<double>{1, 2}));

  triangular_matrix_vector_solve(A, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal,
                                 stdlinalg::detail::mds::mdspan(b.data(), 2), divide);
  EXPECT_EQ(calls, 4);
  EXPECT_EQ(b, x);

  std::vector<double> c{2, 1, 0, 4}, e{2, 9}, y(2);
  stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>,
                                 stdlinalg::detail::mds::layout_left>
      C(c.data(), 2, 2);
  triangular_matrix_vector_solve(C, stdlinalg::lower_triangle, stdlinalg::explicit_diagonal,
                                 stdlinalg::detail::mds::mdspan(e.data(), 2),
                                 stdlinalg::detail::mds::mdspan(y.data(), 2), divide);
  EXPECT_EQ(calls, 6);
  EXPECT_EQ(y, (std::vector<double>{1, 2}));
}

template <class Layout>
void check_order(auto t, auto d) {
  using test::mat2;
  std::vector<mat2> a(25), x(5), b(5), r(5);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<short, 2>, Layout> A(
      a.data(), short(5), short(5));
  auto X = stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<short, 1>>(
      x.data(), short(5));
  test::fill_mat2(A, 1);
  test::fill_mat2(X, 2);
  triangular_matrix_vector_product(A, t, d, X, stdlinalg::detail::mds::mdspan(b.data(), 5));
  triangular_matrix_vector_solve(A, t, d, stdlinalg::detail::mds::mdspan(b.data(), 5),
                                 stdlinalg::detail::mds::mdspan(r.data(), 5), test::left_divide);
  EXPECT_EQ(r, x);
  triangular_matrix_vector_solve(A, t, d, stdlinalg::detail::mds::mdspan(b.data(), 5),
                                 test::left_divide);
  EXPECT_EQ(b, x);
}

TEST(Trsv, KeepsProductOrder) {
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
