#include <stdlinalg.hpp>
#include <stdlinalg/detail/mdspan.hpp>

#include <complex>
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
  auto [x, X] = test::make<T, stdlinalg::detail::mds::layout_stride>(
      stdlinalg::detail::mds::dextents<int, 1>(m), 1);
  auto [y, Y] = test::make<T>(stdlinalg::detail::mds::dextents<int, 1>(n), 2);
  auto [e_buf, E] = test::make<T, Layout>(e, 3);
  auto [a, A] = test::make<T, Layout>(e, 4);
  auto [r, R] = test::make<T, Layout>(e, 4);

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      stdlinalg::detail::at(R, i, j) = X[i] * Y[j];
    }
  }
  matrix_rank_1_update(X, Y, A);
  EXPECT_LINALG_NEAR(A, R);

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      stdlinalg::detail::at(R, i, j) = stdlinalg::detail::at(E, i, j) + X[i] * Y[j];
    }
  }
  matrix_rank_1_update(X, Y, E, A);
  EXPECT_LINALG_NEAR(A, R);

  matrix_rank_1_update(X, Y, E, E);
  EXPECT_LINALG_NEAR(E, R);

  auto [ec, EC] = test::make<T, Layout>(e, 3);
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      stdlinalg::detail::at(R, i, j) = X[i] * stdlinalg::detail::conj_if_needed(Y[j]);
    }
  }
  matrix_rank_1_update_c(X, Y, A);
  EXPECT_LINALG_NEAR(A, R);

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      stdlinalg::detail::at(R, i, j) =
          stdlinalg::detail::at(EC, i, j) + X[i] * stdlinalg::detail::conj_if_needed(Y[j]);
    }
  }
  matrix_rank_1_update_c(X, Y, EC, A);
  EXPECT_LINALG_NEAR(A, R);

  matrix_rank_1_update_c(X, Y, EC, EC);
  EXPECT_LINALG_NEAR(EC, R);
}

TYPED_TEST(Rank1, MatchesReference) {
  for (auto e : {stdlinalg::detail::mds::dextents<int, 2>(3, 5),
                 stdlinalg::detail::mds::dextents<int, 2>(5, 3),
                 stdlinalg::detail::mds::dextents<int, 2>(0, 4),
                 stdlinalg::detail::mds::dextents<int, 2>(4, 0)}) {
    check<TypeParam, stdlinalg::detail::mds::layout_left>(e);
    check<TypeParam, stdlinalg::detail::mds::layout_right>(e);
    check<TypeParam, stdlinalg::detail::mds::layout_stride>(e);
  }
  check<TypeParam, stdlinalg::detail::mds::layout_left>(
      stdlinalg::detail::mds::extents<int, 3, 4>{});
  check<TypeParam, stdlinalg::detail::mds::layout_right>(
      stdlinalg::detail::mds::extents<int, 3, 4>{});
}

TEST(Rank1Extra, ScaledAlphaAndComplexConjugation) {
  using C = std::complex<double>;
  std::vector<C> x{{1.0, 2.0}, {3.0, -1.0}}, y{{0.0, 1.0}, {2.0, 3.0}}, a(4), e(4, C{1, 1});
  stdlinalg::detail::mds::mdspan<C, stdlinalg::detail::mds::dextents<int, 1>> X(x.data(), 2),
      Y(y.data(), 2);
  stdlinalg::detail::mds::mdspan<C, stdlinalg::detail::mds::dextents<int, 2>> A(a.data(), 2, 2),
      E(e.data(), 2, 2);

  C alpha{2.0, -1.0};
  matrix_rank_1_update_c(scaled(alpha, X), Y, E, A);
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      EXPECT_EQ((stdlinalg::detail::at(A, i, j)),
                (stdlinalg::detail::at(E, i, j) + (alpha * X[i]) * std::conj(Y[j])));
    }
  }
}

TEST(Rank1Extra, KeepsProductOrderMat2) {
  using test::mat2;
  for (int ord : {0, 1}) {
    std::vector<mat2> x(3), y(4), a(12), r(12);
    auto X = stdlinalg::detail::mds::mdspan(x.data(), 3);
    auto Y = stdlinalg::detail::mds::mdspan(y.data(), 4);
    test::fill_mat2(X, 1);
    test::fill_mat2(Y, 2);
    auto run = [&](auto A) {
      stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>> R(r.data(), 3,
                                                                                       4);
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++) {
          stdlinalg::detail::at(R, i, j) = X[i] * Y[j];
        }
      }
      matrix_rank_1_update(X, Y, A);
      EXPECT_LINALG_NEAR(A, R);
    };
    if (ord == 0) {
      run(stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>,
                                         stdlinalg::detail::mds::layout_left>(a.data(), 3, 4));
    } else {
      run(stdlinalg::detail::mds::mdspan<mat2, stdlinalg::detail::mds::dextents<int, 2>,
                                         stdlinalg::detail::mds::layout_right>(a.data(), 3, 4));
    }
  }
}

TEST(Rank1Extra, AdlNotHijacked) {
  user::hijacks = 0;
  std::vector<double> x{1, 2}, y{3, 4}, a(4);
  user::VR X(x.data(), 2), Y(y.data(), 2);
  user::MR A(a.data(), 2, 2);
  matrix_rank_1_update_c(X, Y, A);
  EXPECT_EQ(user::hijacks, 0);
  EXPECT_DOUBLE_EQ((stdlinalg::detail::at(A, 1, 1)), 8.0);
}

TEST(Rank1Death, MismatchedExtents) {
  auto [x3, X3] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(3));
  auto [y4, Y4] = test::make<double>(stdlinalg::detail::mds::dextents<int, 1>(4));
  auto [a44, A44] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(4, 4));
  auto [a34, A34] = test::make<double>(stdlinalg::detail::mds::dextents<int, 2>(3, 4));
  EXPECT_PRECONDITION_DEATH(matrix_rank_1_update(X3, Y4, A44));
  EXPECT_PRECONDITION_DEATH(matrix_rank_1_update(X3, Y4, A44, A34));
}
