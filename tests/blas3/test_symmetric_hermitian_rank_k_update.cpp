#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "support/adl_decoy.hpp"
#include "support/test_support.hpp"

using stdlinalg::column_major_t;
using stdlinalg::hermitian_matrix_rank_k_update;
using stdlinalg::layout_blas_packed;
using stdlinalg::lower_triangle;
using stdlinalg::lower_triangle_t;
using stdlinalg::row_major_t;
using stdlinalg::symmetric_matrix_rank_k_update;
using stdlinalg::upper_triangle;
using stdlinalg::upper_triangle_t;

template <class T>
class SymHerRankK : public ::testing::Test {};
TYPED_TEST_SUITE(SymHerRankK, test::ValueTypes);

template <bool Herm, class T, class ALayout, class CLayout>
void check(int n, int k, auto t) {
  T alpha(1.5f);
  auto [a_buf, A] = test::make<T, ALayout>(stdlinalg::detail::mds::dextents<int, 2>(n, k), 1);
  auto [e_buf, E] = test::make<T, CLayout>(stdlinalg::detail::mds::dextents<int, 2>(n, n), 2);
  auto [c_buf, C] = test::make<T, CLayout>(stdlinalg::detail::mds::dextents<int, 2>(n, n), 3);
  test::poison_unused(E, t, stdlinalg::explicit_diagonal);

  auto full_e =
      test::dense(E, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric);
  std::vector<T> r_over(static_cast<std::size_t>(n * n)), r_upd(static_cast<std::size_t>(n * n));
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
      T s{};
      for (int p = 0; p < k; p++) {
        T ajp = Herm ? stdlinalg::detail::conj_if_needed(stdlinalg::detail::at(A, j, p))
                     : stdlinalg::detail::at(A, j, p);
        s += stdlinalg::detail::at(A, i, p) * ajp;
      }
      stdlinalg::detail::at(RO, i, j) = a_eff * s;
      stdlinalg::detail::at(RU, i, j) =
          stdlinalg::detail::at(full_e.view, i, j) + stdlinalg::detail::at(RO, i, j);
    }
  }

  T sentinel(std::numeric_limits<test::real_t<T>>::quiet_NaN());
  test::fill_outside(C, t, sentinel);

  if constexpr (Herm) {
    hermitian_matrix_rank_k_update(alpha, A, C, t);
  } else {
    symmetric_matrix_rank_k_update(alpha, A, C, t);
  }
  EXPECT_TRUE(test::outside_unchanged(C, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(C, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RO, std::max(k, 1));

  if constexpr (Herm) {
    hermitian_matrix_rank_k_update(alpha, A, E, C, t);
  } else {
    symmetric_matrix_rank_k_update(alpha, A, E, C, t);
  }
  EXPECT_TRUE(test::outside_unchanged(C, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(C, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RU, std::max(k, 1));

  test::fill_outside(E, t, sentinel);
  if constexpr (Herm) {
    hermitian_matrix_rank_k_update(alpha, A, E, E, t);
  } else {
    symmetric_matrix_rank_k_update(alpha, A, E, E, t);
  }
  EXPECT_TRUE(test::outside_unchanged(E, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(E, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RU, std::max(k, 1));
}

TYPED_TEST(SymHerRankK, MatchesReference) {
  for (int k : {0, 1, 5}) {
    check<false, TypeParam, stdlinalg::detail::mds::layout_left,
          stdlinalg::detail::mds::layout_left>(4, k, upper_triangle);
    check<false, TypeParam, stdlinalg::detail::mds::layout_right,
          stdlinalg::detail::mds::layout_stride>(4, k, lower_triangle);
    check<true, TypeParam, stdlinalg::detail::mds::layout_stride,
          stdlinalg::detail::mds::layout_right>(4, k, lower_triangle);
    check<true, TypeParam, stdlinalg::detail::mds::layout_left,
          stdlinalg::detail::mds::layout_left>(4, k, upper_triangle);

    check<false, TypeParam, stdlinalg::detail::mds::layout_left,
          layout_blas_packed<upper_triangle_t, column_major_t>>(4, k, upper_triangle);
    check<true, TypeParam, stdlinalg::detail::mds::layout_right,
          layout_blas_packed<lower_triangle_t, row_major_t>>(4, k, lower_triangle);
  }
}

TEST(SymHerRankKExtra, HermitianAlphaRealDiagonalRealAndMat2Order) {
  using C = std::complex<double>;
  std::vector<C> a{{1, 2}, {3, -1}, {2, 1}, {0, 4}}, e(4, C{1.0, 9.0}), c(4);
  stdlinalg::detail::mds::mdspan<C, stdlinalg::detail::mds::dextents<int, 2>> A(a.data(), 2, 2),
      E(e.data(), 2, 2), C_m(c.data(), 2, 2);
  for (int i = 0; i < 2; i++) {
    stdlinalg::detail::at(E, i, i) = C{1.0, std::numeric_limits<double>::quiet_NaN()};
  }
  hermitian_matrix_rank_k_update(C{2.0, 9.0}, A, E, C_m, upper_triangle);
  for (int i = 0; i < 2; i++) {
    EXPECT_EQ((stdlinalg::detail::at(C_m, i, i)).imag(), 0.0);
  }
  EXPECT_EQ((stdlinalg::detail::at(C_m, 0, 1)),
            (C{1.0, 9.0} +
             2.0 * (stdlinalg::detail::at(A, 0, 0) * std::conj(stdlinalg::detail::at(A, 1, 0)) +
                    stdlinalg::detail::at(A, 0, 1) * std::conj(stdlinalg::detail::at(A, 1, 1)))));

  using test::mat2;
  mat2 alpha{1, 2, 0, 1};
  std::vector<mat2> ma(6), mc(9);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> MA(ma.data(), 3,
                                                                                    2),
      MC(mc.data(), 3, 3);
  test::fill_mat2(MA, 1);
  symmetric_matrix_rank_k_update(alpha, MA, MC, upper_triangle);
  for (int i = 0; i < 3; i++) {
    for (int j = i; j < 3; j++) {
      EXPECT_EQ((stdlinalg::detail::at(MC, i, j)),
                (alpha * (stdlinalg::detail::at(MA, i, 0) * stdlinalg::detail::at(MA, j, 0) +
                          stdlinalg::detail::at(MA, i, 1) * stdlinalg::detail::at(MA, j, 1))));
    }
  }
}

TEST(SymHerRankKExtra, AdlAndDeath) {
  user::hijacks = 0;
  std::vector<double> a{1, 2, 3, 4}, c(4);
  user::ML A(a.data(), 2, 2), C(c.data(), 2, 2);
  symmetric_matrix_rank_k_update(1.0, A, C, upper_triangle);
  EXPECT_EQ(user::hijacks, 0);

  auto [a32, A32] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 2));
  auto [c44, C44] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(4, 4));
  auto [c34, C34] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_rank_k_update(1.0, A32, C44, upper_triangle));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_rank_k_update(1.0, A32, C34, upper_triangle));
}
