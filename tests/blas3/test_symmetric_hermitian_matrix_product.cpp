#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::column_major_t;
using stdlinalg::explicit_diagonal;
using stdlinalg::hermitian_matrix_product;
using stdlinalg::layout_blas_packed;
using stdlinalg::lower_triangle;
using stdlinalg::lower_triangle_t;
using stdlinalg::row_major_t;
using stdlinalg::symmetric_matrix_product;
using stdlinalg::upper_triangle;
using stdlinalg::upper_triangle_t;

template <class T>
class SymHerMatProd : public ::testing::Test {};
TYPED_TEST_SUITE(SymHerMatProd, test::ValueTypes);

template <bool Herm, bool Right, class T, class SLayout, class MLayout>
void check(int n, int m, auto t) {
  auto s_ext = stdlinalg::detail::mds::dextents<int, 2>(n, n);
  auto b_ext = Right ? stdlinalg::detail::mds::dextents<int, 2>(m, n)
                     : stdlinalg::detail::mds::dextents<int, 2>(n, m);
  auto [s_buf, S] = test::make<T, SLayout>(s_ext, 1);
  auto [b_buf, B] = test::make<T, MLayout>(b_ext, 2);
  auto [e_buf, E] = test::make<T, MLayout>(b_ext, 3);
  auto [c_buf, C] = test::make<T, MLayout>(b_ext, 4);
  test::poison_unused(S, t, explicit_diagonal);

  auto full_s =
      test::dense(S, t, Herm ? test::matrix_kind::hermitian : test::matrix_kind::symmetric);
  auto [r_buf, R] = test::make<T, stdlinalg::detail::mds::layout_right>(b_ext, 0);
  if constexpr (Right) {
    test::ref_gemm(B, full_s.view, R);
  } else {
    test::ref_gemm(full_s.view, B, R);
  }

  if constexpr (Herm) {
    if constexpr (Right) {
      hermitian_matrix_product(B, S, t, C);
    } else {
      hermitian_matrix_product(S, t, B, C);
    }
  } else {
    if constexpr (Right) {
      symmetric_matrix_product(B, S, t, C);
    } else {
      symmetric_matrix_product(S, t, B, C);
    }
  }
  EXPECT_LINALG_NEAR(C, R, n);

  for (int i = 0; i < b_ext.extent(0); i++) {
    for (int j = 0; j < b_ext.extent(1); j++) {
      stdlinalg::detail::at(R, i, j) += stdlinalg::detail::at(E, i, j);
    }
  }
  if constexpr (Herm) {
    if constexpr (Right) {
      hermitian_matrix_product(B, S, t, E, C);
    } else {
      hermitian_matrix_product(S, t, B, E, C);
    }
  } else {
    if constexpr (Right) {
      symmetric_matrix_product(B, S, t, E, C);
    } else {
      symmetric_matrix_product(S, t, B, E, C);
    }
  }
  EXPECT_LINALG_NEAR(C, R, n);

  if constexpr (Herm) {
    if constexpr (Right) {
      hermitian_matrix_product(B, S, t, E, E);
    } else {
      hermitian_matrix_product(S, t, B, E, E);
    }
  } else {
    if constexpr (Right) {
      symmetric_matrix_product(B, S, t, E, E);
    } else {
      symmetric_matrix_product(S, t, B, E, E);
    }
  }
  EXPECT_LINALG_NEAR(E, R, n);
}

TYPED_TEST(SymHerMatProd, MatchesReference) {
  for (int n : {0, 1, 3}) {
    int m = (n == 0) ? 3 : 4;
    check<false, false, TypeParam, stdlinalg::detail::mds::layout_left,
          stdlinalg::detail::mds::layout_left>(n, m, upper_triangle);
    check<false, true, TypeParam, stdlinalg::detail::mds::layout_right,
          stdlinalg::detail::mds::layout_right>(n, m, lower_triangle);
    check<true, false, TypeParam, stdlinalg::detail::mds::layout_stride,
          stdlinalg::detail::mds::layout_left>(n, m, lower_triangle);
    check<true, true, TypeParam, stdlinalg::detail::mds::layout_left,
          stdlinalg::detail::mds::layout_stride>(n, m, upper_triangle);

    check<false, false, TypeParam, layout_blas_packed<upper_triangle_t, column_major_t>,
          stdlinalg::detail::mds::layout_right>(n, m, upper_triangle);
    check<false, true, TypeParam, layout_blas_packed<lower_triangle_t, row_major_t>,
          stdlinalg::detail::mds::layout_left>(n, m, lower_triangle);
    check<true, false, TypeParam, layout_blas_packed<lower_triangle_t, column_major_t>,
          stdlinalg::detail::mds::layout_left>(n, m, lower_triangle);
    check<true, true, TypeParam, layout_blas_packed<upper_triangle_t, row_major_t>,
          stdlinalg::detail::mds::layout_right>(n, m, upper_triangle);
  }
}

TEST(SymHerMatProdExtra, HermitianDiagImagIgnoredAndMat2Order) {
  using C = std::complex<double>;
  std::vector<C> a{C{2.0, std::numeric_limits<double>::quiet_NaN()}, C{1.0, 2.0}, C{0, 0},
                   C{3.0, std::numeric_limits<double>::quiet_NaN()}};
  std::vector<C> b{C{1, 0}, C{0, 1}, C{2, 0}, C{1, -1}};
  std::vector<C> c(4);
  stdlinalg::detail::mds::mdspan<C, stdlinalg::detail::mds::dextents<int, 2>> A(a.data(), 2, 2),
      B(b.data(), 2, 2), C_m(c.data(), 2, 2);
  hermitian_matrix_product(A, upper_triangle, B, C_m);
  EXPECT_FALSE(std::isnan((stdlinalg::detail::at(C_m, 0, 0)).real()));
  EXPECT_EQ((stdlinalg::detail::at(C_m, 0, 0)),
            (2.0 * stdlinalg::detail::at(B, 0, 0) +
             stdlinalg::detail::at(A, 0, 1) * stdlinalg::detail::at(B, 1, 0)));
  EXPECT_EQ((stdlinalg::detail::at(C_m, 1, 0)),
            (std::conj(stdlinalg::detail::at(A, 0, 1)) * stdlinalg::detail::at(B, 0, 0) +
             3.0 * stdlinalg::detail::at(B, 1, 0)));

  using test::mat2;
  std::vector<mat2> ms(9), mb(12), mc(12), mr(12);
  stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> MS(ms.data(), 3,
                                                                                    3),
      MB(mb.data(), 3, 4), MC(mc.data(), 3, 4), MR(mr.data(), 3, 4);
  test::fill_mat2(MS, 1);
  test::fill_mat2(MB, 2);
  auto full = test::dense(MS, upper_triangle, test::matrix_kind::symmetric);
  test::ref_gemm(full.view, MB, MR);
  symmetric_matrix_product(MS, upper_triangle, MB, MC);
  EXPECT_EQ(mc, mr);
}

TEST(SymHerMatProdDeath, InvalidExtents) {
  auto [a34, A34] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  auto [b44, B44] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(4, 4));
  auto [c34, C34] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_product(A34, upper_triangle, B44, C34));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_product(B44, A34, upper_triangle, C34));
}
