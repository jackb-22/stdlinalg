#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::column_major_t;
using stdlinalg::explicit_diagonal;
using stdlinalg::layout_blas_packed;
using stdlinalg::lower_triangle;
using stdlinalg::lower_triangle_t;
using stdlinalg::row_major_t;
using stdlinalg::scaled;
using stdlinalg::symmetric_matrix_vector_product;
using stdlinalg::upper_triangle;
using stdlinalg::upper_triangle_t;

template <class T>
class Symv : public ::testing::Test {};
TYPED_TEST_SUITE(Symv, test::ValueTypes);

template <class T, class Layout, class Extents>
void check(Extents e, auto t) {
  int n = int(e.extent(0));
  auto [a, A] = test::make<T, Layout>(e, 1);
  auto [x, X] = test::make<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 1>(n), 2);
  auto [y, Y] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 3);
  auto [z, Z] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 4);
  test::poison_unused(A, t, explicit_diagonal);

  auto full = test::dense(A, t, test::matrix_kind::symmetric);
  std::vector<T> ref(static_cast<std::size_t>(n));
  auto R = stdlinalg::detail::mds::mdspan(ref.data(), n);
  test::ref_gemv(full.view, X, R);

  symmetric_matrix_vector_product(A, t, X, Z);
  EXPECT_LINALG_NEAR(Z, R, n);

  for (int i = 0; i < n; i++) {
    ref[std::size_t(i)] += Y[i];
  }
  symmetric_matrix_vector_product(A, t, X, Y, Z);
  EXPECT_LINALG_NEAR(Z, R, n);

  symmetric_matrix_vector_product(A, t, X, Y, Y);
  EXPECT_LINALG_NEAR(Y, R, n);
}

TYPED_TEST(Symv, MatchesReference) {
  for (int n : {0, 1, 5}) {
    auto e = stdlinalg::detail::mds::dextents<int, 2>(n, n);
    for (auto t_tag : {0, 1}) {
      auto run_t = [&](auto t) {
        check<TypeParam, stdlinalg::detail::mds::layout_left>(e, t);
        check<TypeParam, stdlinalg::detail::mds::layout_right>(e, t);
        check<TypeParam, stdlinalg::detail::mds::layout_stride>(e, t);
      };
      if (t_tag == 0) {
        run_t(upper_triangle);
      } else {
        run_t(lower_triangle);
      }
    }
    check<TypeParam, layout_blas_packed<upper_triangle_t, column_major_t>>(e, upper_triangle);
    check<TypeParam, layout_blas_packed<upper_triangle_t, row_major_t>>(e, upper_triangle);
    check<TypeParam, layout_blas_packed<lower_triangle_t, column_major_t>>(e, lower_triangle);
    check<TypeParam, layout_blas_packed<lower_triangle_t, row_major_t>>(e, lower_triangle);
  }
  check<TypeParam, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::extents<int, 4, 4>{}, upper_triangle);
  check<TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::extents<int, 4, 4>{}, lower_triangle);
}

TEST(SymvExtra, ScaledOperand) {
  auto [a, A] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(4, 4), 1);
  auto [x, X] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4), 2);
  auto [y, Y] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4), 3);
  auto [z, Z] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4), 4);
  auto full = test::dense(A, upper_triangle, test::matrix_kind::symmetric);
  std::vector<double> ref(4);
  auto R = stdlinalg::detail::mds::mdspan(ref.data(), 4);
  test::ref_gemv(full.view, X, R);
  for (int i = 0; i < 4; i++) {
    ref[std::size_t(i)] = Y[i] + 2.5 * ref[std::size_t(i)];
  }
  symmetric_matrix_vector_product(scaled(2.5, A), upper_triangle, X, Y, Z);
  EXPECT_LINALG_NEAR(Z, R, 4);
}

TEST(SymvExtra, KeepsProductOrderMat2) {
  using test::mat2;
  for (auto tri : {0, 1}) {
    std::vector<mat2> a(16), x(4), y(4), z(4), r(4);
    stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> A(a.data(), 4,
                                                                                     4);
    stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 1>> X(x.data(), 4),
        Y(y.data(), 4), Z(z.data(), 4), R(r.data(), 4);
    test::fill_mat2(A, 1);
    test::fill_mat2(X, 2);
    test::fill_mat2(Y, 3);
    auto run = [&](auto t) {
      auto full = test::dense(A, t, test::matrix_kind::symmetric);
      test::ref_gemv(full.view, X, R);
      for (int i = 0; i < 4; i++) {
        R[i] = Y[i] + R[i];
      }
      symmetric_matrix_vector_product(A, t, X, Y, Z);
      EXPECT_EQ(z, r);
    };
    if (tri == 0) {
      run(upper_triangle);
    } else {
      run(lower_triangle);
    }
  }
}

TEST(SymvDeath, InvalidExtents) {
  auto [a34, A34] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  auto [a33, A33] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 3));
  auto [x4, X4] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  auto [x3, X3] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  auto [y3, Y3] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  auto [y4, Y4] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_vector_product(A34, upper_triangle, X4, Y3));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_vector_product(A33, upper_triangle, X4, Y3));
  EXPECT_PRECONDITION_DEATH(symmetric_matrix_vector_product(A33, upper_triangle, X3, Y4, Y3));
}
