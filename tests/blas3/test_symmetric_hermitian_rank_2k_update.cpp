#include <stdlinalg.hpp>

#include <complex>
#include <limits>
#include <mdspan>
#include <vector>

#include <gtest/gtest.h>

#include "support/adl_decoy.hpp"
#include "support/test_support.hpp"

using stdlinalg::column_major_t;
using stdlinalg::hermitian_matrix_rank_2k_update;
using stdlinalg::layout_blas_packed;
using stdlinalg::lower_triangle;
using stdlinalg::lower_triangle_t;
using stdlinalg::row_major_t;
using stdlinalg::symmetric_matrix_rank_2k_update;
using stdlinalg::upper_triangle;
using stdlinalg::upper_triangle_t;

template <class T>
class SymHerRank2K : public ::testing::Test {};
TYPED_TEST_SUITE(SymHerRank2K, test::ValueTypes);

template <bool Herm, class T, class ALayout, class CLayout>
void check(int n, int k, auto t) {
  auto [a_buf, A] = test::make<T, ALayout>(std::dextents<int, 2>(n, k), 1);
  auto [b_buf, B] = test::make<T, std::layout_right>(std::dextents<int, 2>(n, k), 2);
  auto [e_buf, E] = test::make<T, CLayout>(std::dextents<int, 2>(n, n), 3);
  auto [c_buf, C] = test::make<T, CLayout>(std::dextents<int, 2>(n, n), 4);
  test::poison_unused(E, t, stdlinalg::explicit_diagonal);

  auto full_e =
      test::dense(E, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric);
  std::vector<T> r_over(static_cast<std::size_t>(n * n)), r_upd(static_cast<std::size_t>(n * n));
  std::mdspan<T, std::dextents<int, 2>> RO(r_over.data(), n, n), RU(r_upd.data(), n, n);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      T s{};
      for (int p = 0; p < k; p++) {
        T bjp = Herm ? stdlinalg::detail::conj_if_needed(B[j, p]) : B[j, p];
        T ajp = Herm ? stdlinalg::detail::conj_if_needed(A[j, p]) : A[j, p];
        s += A[i, p] * bjp + B[i, p] * ajp;
      }
      RO[i, j] = s;
      RU[i, j] = full_e.view[i, j] + s;
    }
  }

  T sentinel(std::numeric_limits<test::real_t<T>>::quiet_NaN());
  test::fill_outside(C, t, sentinel);

  if constexpr (Herm) {
    hermitian_matrix_rank_2k_update(A, B, C, t);
  } else {
    symmetric_matrix_rank_2k_update(A, B, C, t);
  }
  EXPECT_TRUE(test::outside_unchanged(C, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(C, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RO, std::max(k, 1));

  if constexpr (Herm) {
    hermitian_matrix_rank_2k_update(A, B, E, C, t);
  } else {
    symmetric_matrix_rank_2k_update(A, B, E, C, t);
  }
  EXPECT_TRUE(test::outside_unchanged(C, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(C, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RU, std::max(k, 1));

  test::fill_outside(E, t, sentinel);
  if constexpr (Herm) {
    hermitian_matrix_rank_2k_update(A, B, E, E, t);
  } else {
    symmetric_matrix_rank_2k_update(A, B, E, E, t);
  }
  EXPECT_TRUE(test::outside_unchanged(E, t, sentinel));
  EXPECT_LINALG_NEAR(
      test::dense(E, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric).view,
      RU, std::max(k, 1));
}

TYPED_TEST(SymHerRank2K, MatchesReference) {
  for (int k : {0, 1, 5}) {
    check<false, TypeParam, std::layout_left, std::layout_left>(4, k, upper_triangle);
    check<false, TypeParam, std::layout_right, std::layout_stride>(4, k, lower_triangle);
    check<true, TypeParam, std::layout_stride, std::layout_right>(4, k, lower_triangle);
    check<true, TypeParam, std::layout_left, std::layout_left>(4, k, upper_triangle);

    check<false, TypeParam, std::layout_left, layout_blas_packed<upper_triangle_t, column_major_t>>(
        4, k, upper_triangle);
    check<true, TypeParam, std::layout_right, layout_blas_packed<lower_triangle_t, row_major_t>>(
        4, k, lower_triangle);
  }
}

TEST(SymHerRank2KExtra, HermitianDiagRealAndMat2Order) {
  using C = std::complex<double>;
  std::vector<C> a{{1, 2}, {3, -1}, {2, 1}, {0, 4}}, b{{-1, 1}, {2, 0}, {1, -3}, {4, 2}},
      e(4, C{0.5, std::numeric_limits<double>::quiet_NaN()}), c(4);
  std::mdspan<C, std::dextents<int, 2>> A(a.data(), 2, 2), B(b.data(), 2, 2), E(e.data(), 2, 2),
      C_m(c.data(), 2, 2);
  hermitian_matrix_rank_2k_update(A, B, E, C_m, lower_triangle);
  for (int i = 0; i < 2; i++) {
    EXPECT_EQ((C_m[i, i]).imag(), 0.0);
  }

  using test::mat2;
  std::vector<mat2> ma(6), mb(6), mc(9);
  std::mdspan<mat2, std::dextents<int, 2>> MA(ma.data(), 3, 2), MB(mb.data(), 3, 2),
      MC(mc.data(), 3, 3);
  test::fill_mat2(MA, 1);
  test::fill_mat2(MB, 2);
  symmetric_matrix_rank_2k_update(MA, MB, MC, lower_triangle);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j <= i; j++) {
      EXPECT_EQ((MC[i, j]), ((MA[i, 0] * MB[j, 0] + MB[i, 0] * MA[j, 0]) +
                             (MA[i, 1] * MB[j, 1] + MB[i, 1] * MA[j, 1])));
    }
  }
}

TEST(SymHerRank2KExtra, AdlAndDeath) {
  user::hijacks = 0;
  std::vector<double> a{1, 2, 3, 4}, b{5, 6, 7, 8}, c(4);
  auto A = user::make_view<user::ML>(a.data(), 2, 2), B = user::make_view<user::ML>(b.data(), 2, 2),
       C = user::make_view<user::ML>(c.data(), 2, 2);
  symmetric_matrix_rank_2k_update(A, B, C, upper_triangle);
  EXPECT_EQ(user::hijacks, 0);

  auto [a32, A32] = test::make<double>(std::dextents<int, 2>(3, 2));
  auto [b34, B34] = test::make<double>(std::dextents<int, 2>(3, 4));
  auto [c33, C33] = test::make<double>(std::dextents<int, 2>(3, 3));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_rank_2k_update(A32, B34, C33, upper_triangle));
}
