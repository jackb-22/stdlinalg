#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::column_major_t;
using stdlinalg::hermitian_matrix_rank_1_update;
using stdlinalg::layout_blas_packed;
using stdlinalg::lower_triangle;
using stdlinalg::lower_triangle_t;
using stdlinalg::row_major_t;
using stdlinalg::symmetric_matrix_rank_1_update;
using stdlinalg::upper_triangle;
using stdlinalg::upper_triangle_t;

template <class T>
class SymHerRank1 : public ::testing::Test {};
TYPED_TEST_SUITE(SymHerRank1, test::ValueTypes);

template <bool Herm, class T, class Layout, class Extents>
void check(Extents e, auto t) {
  int n = int(e.extent(0));
  T alpha(2.5f);
  auto [x, X] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 1);
  auto [e_buf, E] = test::make<T, Layout>(e, 2);
  auto [a, A] = test::make<T, Layout>(e, 3);
  test::poison_unused(E, t, stdlinalg::explicit_diagonal);

  auto full_e =
      test::dense(E, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric);
  std::vector<T> r_over(std::size_t(n * n)), r_upd(std::size_t(n * n));
  stdlinalg::detail::mds::mdspan<T, stdlinalg::detail::mds::dextents<int, 2>> RO(r_over.data(), n,
                                                                                 n),
      RU(r_upd.data(), n, n);
  auto a_eff = [&] {
    if constexpr (Herm) {
      return stdlinalg::detail::real_if_needed(alpha);
    } else {
      return alpha;
    }
  }();
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      T yj = Herm ? stdlinalg::detail::conj_if_needed(X[j]) : X[j];
      stdlinalg::detail::at(RO, i, j) = a_eff * X[i] * yj;
      stdlinalg::detail::at(RU, i, j) =
          stdlinalg::detail::at(full_e.view, i, j) + stdlinalg::detail::at(RO, i, j);
    }
  }

  T sentinel(std::numeric_limits<test::real_t<T>>::quiet_NaN());
  test::fill_outside(A, t, sentinel);

  if constexpr (Herm) {
    hermitian_matrix_rank_1_update(alpha, X, A, t);
  } else {
    symmetric_matrix_rank_1_update(alpha, X, A, t);
  }
  EXPECT_TRUE(test::outside_unchanged(A, t, sentinel));
  auto got_o =
      test::dense(A, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric);
  EXPECT_LINALG_NEAR(got_o.view, RO);

  if constexpr (Herm) {
    hermitian_matrix_rank_1_update(alpha, X, E, A, t);
  } else {
    symmetric_matrix_rank_1_update(alpha, X, E, A, t);
  }
  EXPECT_TRUE(test::outside_unchanged(A, t, sentinel));
  auto got_u =
      test::dense(A, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric);
  EXPECT_LINALG_NEAR(got_u.view, RU);

  test::fill_outside(E, t, sentinel);
  if constexpr (Herm) {
    hermitian_matrix_rank_1_update(alpha, X, E, E, t);
  } else {
    symmetric_matrix_rank_1_update(alpha, X, E, E, t);
  }
  EXPECT_TRUE(test::outside_unchanged(E, t, sentinel));
  auto got_alias =
      test::dense(E, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric);
  EXPECT_LINALG_NEAR(got_alias.view, RU);
}

TYPED_TEST(SymHerRank1, MatchesReference) {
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

TEST(SymHerRank1Extra, HermitianAlphaRealPartAndDiagonalExactlyReal) {
  using C = std::complex<double>;
  std::vector<C> x{{1.0, 2.0}, {-3.0, 1.5}, {0.5, -2.5}};
  std::vector<C> e(9, C{1.0, 9.0}), a(9, C{0.0, 0.0});
  stdlinalg::detail::mds::mdspan<C, stdlinalg::detail::mds::dextents<int, 1>> X(x.data(), 3);
  stdlinalg::detail::mds::mdspan<C, stdlinalg::detail::mds::dextents<int, 2>> E(e.data(), 3, 3),
      A(a.data(), 3, 3);
  for (int i = 0; i < 3; i++) {
    stdlinalg::detail::at(E, i, i) = C{2.0, std::numeric_limits<double>::quiet_NaN()};
  }

  hermitian_matrix_rank_1_update(C{2.0, 5.0}, X, E, A, upper_triangle);
  for (int i = 0; i < 3; i++) {
    EXPECT_EQ((stdlinalg::detail::at(A, i, i)).imag(), 0.0);
    EXPECT_DOUBLE_EQ((stdlinalg::detail::at(A, i, i)).real(), 2.0 + 2.0 * std::norm(X[i]));
  }
  EXPECT_EQ((stdlinalg::detail::at(A, 0, 1)), (C{1.0, 9.0} + 2.0 * X[0] * std::conj(X[1])));
}

TEST(SymHerRank1Extra, NegativeAlphaAndMat2) {
  using test::mat2;
  mat2 alpha{-1, 2, 0, 1};
  std::vector<mat2> x(4), a(16), r(16);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 1>> X(x.data(), 4);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> A(a.data(), 4, 4),
      R(r.data(), 4, 4);
  test::fill_mat2(X, 1);
  symmetric_matrix_rank_1_update(alpha, X, A, upper_triangle);
  for (int i = 0; i < 4; i++) {
    for (int j = i; j < 4; j++) {
      EXPECT_EQ((stdlinalg::detail::at(A, i, j)), (alpha * X[i] * X[j]));
    }
  }
}

template <class S, class V, class M, class T>
concept can_syr = requires(S s, V v, M m, T t) { symmetric_matrix_rank_1_update(s, v, m, t); };

TEST(SymHerRank1Extra, ConstraintsAndDeath) {
  using V = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 1>>;
  using M = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>>;
  using CM = stdlinalg::detail::mds::mdspan<const double, stdlinalg::detail::mds::dextents<int, 2>>;
  using MS = stdlinalg::detail::mds::mdspan<double, stdlinalg::detail::mds::dextents<int, 2>,
                                            stdlinalg::detail::mds::layout_stride>;
  static_assert(can_syr<double, V, M, decltype(upper_triangle)>);
  static_assert(can_syr<double, V, MS, decltype(upper_triangle)>);
  static_assert(!can_syr<double, V, CM, decltype(upper_triangle)>);

  auto [x3, X3] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  auto [x4, X4] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  auto [a34, A34] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  auto [a33, A33] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 3));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_rank_1_update(1.0, X3, A34, upper_triangle));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_rank_1_update(1.0, X4, A33, upper_triangle));
}
