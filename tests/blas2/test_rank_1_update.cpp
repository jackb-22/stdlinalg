#include <stdlinalg.hpp>

#include <complex>
#include <mdspan>
#include <vector>

#include <gtest/gtest.h>

#include "support/adl_decoy.hpp"
#include "support/test_support.hpp"

using stdlinalg::matrix_rank_1_update;
using stdlinalg::matrix_rank_1_update_c;
using stdlinalg::scaled;

template <class T>
class Rank1 : public ::testing::Test {};
TYPED_TEST_SUITE(Rank1, test::ValueTypes);

template <class T, class Layout, class Extents>
void check(Extents e) {
  int m = int(e.extent(0));
  int n = int(e.extent(1));
  auto [x, X] = test::make<T, std::layout_stride>(std::dextents<int, 1>(m), 1);
  auto [y, Y] = test::make<T>(std::dextents<int, 1>(n), 2);
  auto [e_buf, E] = test::make<T, Layout>(e, 3);
  auto [a, A] = test::make<T, Layout>(e, 4);
  auto [r, R] = test::make<T, Layout>(e, 4);

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      R[i, j] = X[i] * Y[j];
    }
  }
  matrix_rank_1_update(X, Y, A);
  EXPECT_LINALG_NEAR(A, R);

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      R[i, j] = E[i, j] + X[i] * Y[j];
    }
  }
  matrix_rank_1_update(X, Y, E, A);
  EXPECT_LINALG_NEAR(A, R);

  matrix_rank_1_update(X, Y, E, E);
  EXPECT_LINALG_NEAR(E, R);

  auto [ec, EC] = test::make<T, Layout>(e, 3);
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      R[i, j] = X[i] * stdlinalg::detail::conj_if_needed(Y[j]);
    }
  }
  matrix_rank_1_update_c(X, Y, A);
  EXPECT_LINALG_NEAR(A, R);

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      R[i, j] = EC[i, j] + X[i] * stdlinalg::detail::conj_if_needed(Y[j]);
    }
  }
  matrix_rank_1_update_c(X, Y, EC, A);
  EXPECT_LINALG_NEAR(A, R);

  matrix_rank_1_update_c(X, Y, EC, EC);
  EXPECT_LINALG_NEAR(EC, R);
}

TYPED_TEST(Rank1, MatchesReference) {
  for (auto e : {std::dextents<int, 2>(3, 5), std::dextents<int, 2>(5, 3),
                 std::dextents<int, 2>(0, 4), std::dextents<int, 2>(4, 0)}) {
    check<TypeParam, std::layout_left>(e);
    check<TypeParam, std::layout_right>(e);
    check<TypeParam, std::layout_stride>(e);
  }
  check<TypeParam, std::layout_left>(std::extents<int, 3, 4>{});
  check<TypeParam, std::layout_right>(std::extents<int, 3, 4>{});
}

TEST(Rank1Extra, ScaledAlphaAndComplexConjugation) {
  using C = std::complex<double>;
  std::vector<C> x{{1.0, 2.0}, {3.0, -1.0}}, y{{0.0, 1.0}, {2.0, 3.0}}, a(4), e(4, C{1, 1});
  std::mdspan<C, std::dextents<int, 1>> X(x.data(), 2), Y(y.data(), 2);
  std::mdspan<C, std::dextents<int, 2>> A(a.data(), 2, 2), E(e.data(), 2, 2);

  C alpha{2.0, -1.0};
  matrix_rank_1_update_c(scaled(alpha, X), Y, E, A);
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      EXPECT_EQ((A[i, j]), (E[i, j] + (alpha * X[i]) * std::conj(Y[j])));
    }
  }
}

TEST(Rank1Extra, KeepsProductOrderMat2) {
  using test::mat2;
  for (int ord : {0, 1}) {
    std::vector<mat2> x(3), y(4), a(12), r(12);
    auto X = std::mdspan(x.data(), 3);
    auto Y = std::mdspan(y.data(), 4);
    test::fill_mat2(X, 1);
    test::fill_mat2(Y, 2);
    auto run = [&](auto A) {
      std::mdspan<mat2, std::dextents<int, 2>> R(r.data(), 3, 4);
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++) {
          R[i, j] = X[i] * Y[j];
        }
      }
      matrix_rank_1_update(X, Y, A);
      EXPECT_LINALG_NEAR(A, R);
    };
    if (ord == 0) {
      run(std::mdspan<mat2, std::dextents<int, 2>, std::layout_left>(a.data(), 3, 4));
    } else {
      run(std::mdspan<mat2, std::dextents<int, 2>, std::layout_right>(a.data(), 3, 4));
    }
  }
}

TEST(Rank1Extra, AdlNotHijacked) {
  user::hijacks = 0;
  std::vector<double> x{1, 2}, y{3, 4}, a(4);
  auto X = user::make_view<user::VR>(x.data(), 2), Y = user::make_view<user::VR>(y.data(), 2);
  auto A = user::make_view<user::MR>(a.data(), 2, 2);
  matrix_rank_1_update_c(X, Y, A);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_DOUBLE_EQ((A[1, 1]), 8.0);
}

TEST(Rank1Death, MismatchedExtents) {
  auto [x3, X3] = test::make<double>(std::dextents<int, 1>(3));
  auto [y4, Y4] = test::make<double>(std::dextents<int, 1>(4));
  auto [a44, A44] = test::make<double>(std::dextents<int, 2>(4, 4));
  auto [a34, A34] = test::make<double>(std::dextents<int, 2>(3, 4));
  EXPECT_PRECONDITION_DEATH(matrix_rank_1_update(X3, Y4, A44));
  EXPECT_PRECONDITION_DEATH(matrix_rank_1_update(X3, Y4, A44, A34));
}
