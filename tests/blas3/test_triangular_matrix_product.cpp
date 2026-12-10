#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::column_major_t;
using stdlinalg::explicit_diagonal;
using stdlinalg::implicit_unit_diagonal;
using stdlinalg::layout_blas_packed;
using stdlinalg::lower_triangle;
using stdlinalg::lower_triangle_t;
using stdlinalg::row_major_t;
using stdlinalg::triangular_matrix_left_product;
using stdlinalg::triangular_matrix_product;
using stdlinalg::triangular_matrix_right_product;
using stdlinalg::upper_triangle;
using stdlinalg::upper_triangle_t;

template <class T>
class Trmm : public ::testing::Test {};
TYPED_TEST_SUITE(Trmm, test::ValueTypes);

template <bool Right, class T, class TLayout, class MLayout>
void check(int n, int m, auto t, auto d) {
  auto a_ext = stdlinalg::detail::mds::dextents<int, 2>(n, n);
  auto b_ext = Right ? stdlinalg::detail::mds::dextents<int, 2>(m, n)
                     : stdlinalg::detail::mds::dextents<int, 2>(n, m);
  auto [a_buf, A] = test::make<T, TLayout>(a_ext, 1);
  auto [b_buf, B] = test::make<T, MLayout>(b_ext, 2);
  auto [e_buf, E] = test::make<T, MLayout>(b_ext, 3);
  auto [c_buf, C] = test::make<T, MLayout>(b_ext, 4);
  test::poison_unused(A, t, d);

  auto full_a = test::dense(A, t, test::matrix_kind::triangular, d);
  auto [r_buf, R] = test::make<T, stdlinalg::detail::mds::layout_right>(b_ext, 0);
  if constexpr (Right) {
    test::ref_gemm(B, full_a.view, R);
  } else {
    test::ref_gemm(full_a.view, B, R);
  }

  if constexpr (Right) {
    triangular_matrix_product(B, A, t, d, C);
  } else {
    triangular_matrix_product(A, t, d, B, C);
  }
  EXPECT_LINALG_NEAR(C, R, n);

  auto [ip_buf, IP] = test::make<T, MLayout>(b_ext, 2);
  if constexpr (Right) {
    triangular_matrix_right_product(A, t, d, IP);
  } else {
    triangular_matrix_left_product(A, t, d, IP);
  }
  EXPECT_LINALG_NEAR(IP, R, n);

  for (int i = 0; i < b_ext.extent(0); i++) {
    for (int j = 0; j < b_ext.extent(1); j++) {
      stdlinalg::detail::at(R, i, j) += stdlinalg::detail::at(E, i, j);
    }
  }
  if constexpr (Right) {
    triangular_matrix_product(B, A, t, d, E, C);
  } else {
    triangular_matrix_product(A, t, d, B, E, C);
  }
  EXPECT_LINALG_NEAR(C, R, n);

  if constexpr (Right) {
    triangular_matrix_product(B, A, t, d, E, E);
  } else {
    triangular_matrix_product(A, t, d, B, E, E);
  }
  EXPECT_LINALG_NEAR(E, R, n);
}

TYPED_TEST(Trmm, MatchesReference) {
  for (int n : {0, 1, 4}) {
    int m = (n == 0) ? 3 : 3;
    check<false, TypeParam, stdlinalg::detail::mds::layout_left,
          stdlinalg::detail::mds::layout_left>(n, m, upper_triangle, explicit_diagonal);
    check<false, TypeParam, stdlinalg::detail::mds::layout_right,
          stdlinalg::detail::mds::layout_right>(n, m, lower_triangle, implicit_unit_diagonal);
    check<true, TypeParam, stdlinalg::detail::mds::layout_stride,
          stdlinalg::detail::mds::layout_left>(n, m, lower_triangle, explicit_diagonal);
    check<true, TypeParam, stdlinalg::detail::mds::layout_left,
          stdlinalg::detail::mds::layout_right>(n, m, upper_triangle, implicit_unit_diagonal);

    check<false, TypeParam, layout_blas_packed<upper_triangle_t, column_major_t>,
          stdlinalg::detail::mds::layout_right>(n, m, upper_triangle, implicit_unit_diagonal);
    check<true, TypeParam, layout_blas_packed<lower_triangle_t, row_major_t>,
          stdlinalg::detail::mds::layout_left>(n, m, lower_triangle, explicit_diagonal);
  }
}

TEST(TrmmExtra, KeepsProductOrderMat2) {
  using test::mat2;
  for (int side : {0, 1}) {
    std::vector<mat2> a(16), b(12), r(12);
    stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> A(a.data(), 4,
                                                                                     4);
    test::fill_mat2(A, 1);
    auto full = test::dense(A, upper_triangle, test::matrix_kind::triangular, explicit_diagonal);
    if (side == 0) {
      stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> B(b.data(), 4,
                                                                                       3),
          R(r.data(), 4, 3);
      test::fill_mat2(B, 2);
      test::ref_gemm(full.view, B, R);
      triangular_matrix_left_product(A, upper_triangle, explicit_diagonal, B);
      EXPECT_EQ(b, r);
    } else {
      stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> B(b.data(), 3,
                                                                                       4),
          R(r.data(), 3, 4);
      test::fill_mat2(B, 2);
      test::ref_gemm(B, full.view, R);
      triangular_matrix_right_product(A, upper_triangle, explicit_diagonal, B);
      EXPECT_EQ(b, r);
    }
  }
}

TEST(TrmmDeath, InvalidExtents) {
  auto [a34, A34] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  auto [a33, A33] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 3));
  auto [c44, C44] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(4, 4));
  EXPECT_PRECONDITION_DEATH(
      triangular_matrix_left_product(A34, upper_triangle, explicit_diagonal, C44));
  EXPECT_PRECONDITION_DEATH(
      triangular_matrix_left_product(A33, upper_triangle, explicit_diagonal, C44));
  EXPECT_PRECONDITION_DEATH(
      triangular_matrix_right_product(A33, upper_triangle, explicit_diagonal, C44));
}
