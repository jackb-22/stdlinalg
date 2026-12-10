#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::column_major_t;
using stdlinalg::hermitian_matrix_rank_2_update;
using stdlinalg::layout_blas_packed;
using stdlinalg::lower_triangle;
using stdlinalg::lower_triangle_t;
using stdlinalg::row_major_t;
using stdlinalg::symmetric_matrix_rank_2_update;
using stdlinalg::upper_triangle;
using stdlinalg::upper_triangle_t;

template <class T>
class SymHerRank2 : public ::testing::Test {};
TYPED_TEST_SUITE(SymHerRank2, test::ValueTypes);

template <bool Herm, class T, class Layout, class Extents>
void check(Extents e, auto t) {
  int n = int(e.extent(0));
  auto [x, X] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 1);
  auto [y, Y] = test::make<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 1>(n), 2);
  auto [e_buf, E] = test::make<T, Layout>(e, 3);
  auto [a, A] = test::make<T, Layout>(e, 4);
  test::poison_unused(E, t, stdlinalg::explicit_diagonal);

  auto full_e =
      test::dense(E, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric);
  std::vector<T> r_over(std::size_t(n * n)), r_upd(std::size_t(n * n));
  stdlinalg::detail::mds::mdspan<T, stdlinalg::detail::mds::dextents<int, 2>> RO(r_over.data(), n,
                                                                                 n),
      RU(r_upd.data(), n, n);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      T yj = Herm ? stdlinalg::detail::conj_if_needed(Y[j]) : Y[j];
      T xj = Herm ? stdlinalg::detail::conj_if_needed(X[j]) : X[j];
      stdlinalg::detail::at(RO, i, j) = X[i] * yj + Y[i] * xj;
      stdlinalg::detail::at(RU, i, j) =
          stdlinalg::detail::at(full_e.view, i, j) + stdlinalg::detail::at(RO, i, j);
    }
  }

  T sentinel(std::numeric_limits<test::real_t<T>>::quiet_NaN());
  test::fill_outside(A, t, sentinel);

  if constexpr (Herm) {
    hermitian_matrix_rank_2_update(X, Y, A, t);
  } else {
    symmetric_matrix_rank_2_update(X, Y, A, t);
  }
  EXPECT_TRUE(test::outside_unchanged(A, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(A, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RO);

  if constexpr (Herm) {
    hermitian_matrix_rank_2_update(X, Y, E, A, t);
  } else {
    symmetric_matrix_rank_2_update(X, Y, E, A, t);
  }
  EXPECT_TRUE(test::outside_unchanged(A, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(A, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RU);

  test::fill_outside(E, t, sentinel);
  if constexpr (Herm) {
    hermitian_matrix_rank_2_update(X, Y, E, E, t);
  } else {
    symmetric_matrix_rank_2_update(X, Y, E, E, t);
  }
  EXPECT_TRUE(test::outside_unchanged(E, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(E, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RU);
}

TYPED_TEST(SymHerRank2, MatchesReference) {
  for (int n : {0, 1, 5}) {
    auto e = stdlinalg::detail::mds::dextents<int, 2>(n, n);
    check<false, TypeParam, stdlinalg::detail::mds::layout_left>(e, upper_triangle);
    check<false, TypeParam, stdlinalg::detail::mds::layout_right>(e, lower_triangle);
    check<false, TypeParam, stdlinalg::detail::mds::layout_stride>(e, upper_triangle);
    check<true, TypeParam, stdlinalg::detail::mds::layout_left>(e, lower_triangle);
    check<true, TypeParam, stdlinalg::detail::mds::layout_right>(e, upper_triangle);
    check<true, TypeParam, stdlinalg::detail::mds::layout_stride>(e, lower_triangle);

    check<false, TypeParam, layout_blas_packed<upper_triangle_t, column_major_t>>(e,
                                                                                  upper_triangle);
    check<false, TypeParam, layout_blas_packed<lower_triangle_t, row_major_t>>(e, lower_triangle);
    check<true, TypeParam, layout_blas_packed<upper_triangle_t, row_major_t>>(e, upper_triangle);
    check<true, TypeParam, layout_blas_packed<lower_triangle_t, column_major_t>>(e, lower_triangle);
  }
  check<false, TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::extents<int, 3, 3>{}, upper_triangle);
  check<true, TypeParam, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::extents<int, 3, 3>{}, lower_triangle);
}

TEST(SymHerRank2Extra, HermitianDiagRealAndMat2Order) {
  using C = std::complex<double>;
  std::vector<C> x{{1.0, 2.0}, {-1.0, 0.5}}, y{{2.0, -1.0}, {3.0, 1.0}},
      e(4, C{0.5, std::numeric_limits<double>::quiet_NaN()}), a(4);
  stdlinalg::detail::mds::mdspan<C, stdlinalg::detail::mds::dextents<int, 1>> X(x.data(), 2),
      Y(y.data(), 2);
  stdlinalg::detail::mds::mdspan<C, stdlinalg::detail::mds::dextents<int, 2>> E(e.data(), 2, 2),
      A(a.data(), 2, 2);
  hermitian_matrix_rank_2_update(X, Y, E, A, lower_triangle);
  for (int i = 0; i < 2; i++) {
    EXPECT_EQ((stdlinalg::detail::at(A, i, i)).imag(), 0.0);
  }

  using test::mat2;
  std::vector<mat2> mx(3), my(3), ma(9);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 1>> MX(mx.data(), 3),
      MY(my.data(), 3);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> MA(ma.data(), 3,
                                                                                    3);
  test::fill_mat2(MX, 1);
  test::fill_mat2(MY, 2);
  symmetric_matrix_rank_2_update(MX, MY, MA, lower_triangle);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j <= i; j++) {
      EXPECT_EQ((stdlinalg::detail::at(MA, i, j)), (MX[i] * MY[j] + MY[i] * MX[j]));
    }
  }
}

TEST(SymHerRank2Death, MismatchedExtents) {
  auto [x3, X3] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  auto [y4, Y4] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  auto [a33, A33] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 3));
  auto [a34, A34] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_rank_2_update(X3, Y4, A33, upper_triangle));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_rank_2_update(X3, X3, A34, upper_triangle));
}
