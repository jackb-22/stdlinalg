#include <stdlinalg.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"

using stdlinalg::matrix_inf_norm;

template <class T>
class InfNorm : public ::testing::Test {};
TYPED_TEST_SUITE(InfNorm, test::ValueTypes);

// matrix_inf_norm is written in terms of matrix_one_norm, so this must not be
template <class M>
double reference(M a) {
  double norm = 0;
  for (int i = 0; i < int(a.extent(0)); i++) {
    double sum = 0;
    for (int j = 0; j < int(a.extent(1)); j++) {
      sum += double(std::abs(a[i, j]));
    }
    norm = std::max(norm, sum);
  }
  return norm;
}

template <class T, class Layout, class Extents>
void check(Extents e) {
  using R = test::real_t<T>;
  auto [a, A] = test::make<T, Layout>(e);
  R r = R(reference(A));
  static_assert(std::is_same_v<decltype(matrix_inf_norm(A)), R>);
  static_assert(std::is_same_v<decltype(matrix_inf_norm(A, T(0))), T>);
  EXPECT_LINALG_NEAR(matrix_inf_norm(A), r, A.extent(1));
  EXPECT_LINALG_NEAR(matrix_inf_norm(A, R(-3)), R(-3) + r, A.extent(1));
  EXPECT_LINALG_NEAR(matrix_inf_norm(A, T(4)), T(4) + r, A.extent(1));
}

template <class T, class Extents>
void check_layouts(Extents e) {
  check<T, std::layout_left>(e);
  check<T, std::layout_right>(e);
  check<T, std::layout_stride>(e);
}

TYPED_TEST(InfNorm, MatchesReference) {
  check_layouts<TypeParam>(std::dextents<int, 2>(7, 5));
  check_layouts<TypeParam>(std::dextents<int, 2>(5, 7));
  check_layouts<TypeParam>(std::dextents<int, 2>(1, 6));
  check_layouts<TypeParam>(std::dextents<int, 2>(6, 1));
  check_layouts<TypeParam>(std::extents<int, 3, 4>{});
}

// Rows sum to 6, 15; columns to 5, 7, 9
TEST(InfNorm, IsTheLargestRowSum) {
  std::vector<double> a{1, -2, 3, -4, 5, -6};
  auto A = std::mdspan(a.data(), 2, 3);
  EXPECT_EQ(matrix_inf_norm(A), 15.0);
  EXPECT_EQ(matrix_inf_norm(A, -20.0), -5.0);  // init is added with its sign
}

// The largest row may come first, in the middle or last
TEST(InfNorm, LooksAtEveryRow) {
  for (std::size_t k = 0; k < 3; k++) {
    std::vector<double> a{1, 1, 1};
    a[k] = -8;
    EXPECT_EQ(matrix_inf_norm(std::mdspan(a.data(), 3, 1)), 8.0) << k;
  }
}

TYPED_TEST(InfNorm, EmptyIsInit) {
  using R = test::real_t<TypeParam>;
  for (auto e :
       {std::dextents<int, 2>(3, 0), std::dextents<int, 2>(0, 3), std::dextents<int, 2>(0, 0)}) {
    auto [a, A] = test::make<TypeParam>(e);
    EXPECT_EQ(matrix_inf_norm(A), R(0));
    EXPECT_EQ(matrix_inf_norm(A, R(-5)), R(-5));
  }
  // Exactly init: adding a norm of zero would turn -0.0 into 0.0
  auto [a, A] = test::make<TypeParam>(std::dextents<int, 2>(0, 3));
  EXPECT_TRUE(std::signbit(matrix_inf_norm(A, R(-0.0))));
}

// Unlike vector_abs_sum, a complex element counts as its modulus: |3 + 4i| = 5, not 7
TEST(InfNorm, ComplexUsesTheModulus) {
  using C = std::complex<double>;
  std::vector<C> z{{3, 4}, {-5, 12}, {0, 1}, {0, 0}};
  auto Z = std::mdspan(z.data(), 2, 2);
  EXPECT_EQ(matrix_inf_norm(Z), 18.0);
  EXPECT_EQ(matrix_inf_norm(Z, C(1, 2)), C(19, 2));
}

TEST(InfNorm, Integers) {
  std::vector<int> a{1, -2, 3, -4};
  EXPECT_EQ(matrix_inf_norm(std::mdspan(a.data(), 2, 2)), 7);
  std::vector<unsigned char> b{200, 200};  // 400 does not fit in an unsigned char
  EXPECT_EQ(matrix_inf_norm(std::mdspan(b.data(), 1, 2), 0), 400);
}

// Remarks: a higher-precision Scalar is used for the intermediate sums
TEST(InfNorm, AccumulatesInScalarPrecision) {
  std::vector<float> f(9, 1.0f);
  f[0] = 1e8f;  // in float, 1e8 + 1 == 1e8
  EXPECT_EQ(matrix_inf_norm(std::mdspan(f.data(), 1, 9), 0.0), 1e8 + 8);
}

// std::max would drop a NaN, depending on which row it is in
TYPED_TEST(InfNorm, PropagatesNan) {
  using L = std::numeric_limits<test::real_t<TypeParam>>;
  for (std::size_t k = 0; k < 6; k++) {
    std::vector<TypeParam> a(6, TypeParam(1));
    a[k] = TypeParam(L::quiet_NaN());
    EXPECT_TRUE(std::isnan(matrix_inf_norm(std::mdspan(a.data(), 3, 2)))) << k;
  }
}

TYPED_TEST(InfNorm, PropagatesInf) {
  using L = std::numeric_limits<test::real_t<TypeParam>>;
  std::vector<TypeParam> a{TypeParam(1), TypeParam(-L::infinity()), TypeParam(2), TypeParam(3)};
  EXPECT_EQ(matrix_inf_norm(std::mdspan(a.data(), 2, 2)), L::infinity());
}

TEST(InfNorm, ConstInputsAndViews) {
  std::vector<double> a{1, -2, 3, -4, 5, -6};
  std::mdspan<const double, std::extents<std::size_t, 2, 3>> A(a.data());
  EXPECT_EQ(matrix_inf_norm(A), 15.0);
  EXPECT_EQ(matrix_inf_norm(stdlinalg::scaled(-2.0, A)), 30.0);
  EXPECT_EQ(matrix_inf_norm(stdlinalg::transposed(A)), 9.0);
}

template <class M, class... Scalar>
concept can_inf_norm = requires(M A, Scalar... init) { matrix_inf_norm(A, init...); };

template <std::size_t Rank>
using view = std::mdspan<double, std::dextents<int, Rank>>;

static_assert(can_inf_norm<view<2>> && can_inf_norm<view<2>, float>);
static_assert(!can_inf_norm<view<1>> && !can_inf_norm<view<1>, float>);  // not a matrix
static_assert(!can_inf_norm<view<2>, view<2>>);                          // init must be a scalar
